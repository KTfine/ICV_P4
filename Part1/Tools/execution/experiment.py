"""One coordinator for data preparation, four initializers, 3DGS training and scoring."""
from pathlib import Path
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from Part1.Tools.records.storage import read_json, write_json, digest
from Part1.Tools.configs.paths import configure_pretrained, environment_sources, run_directory
from Part1.Tools.records.reporting import collect_part1

from Part1.Tools.configs.settings import PROJECT, SCENES, METHODS, MANIFESTS, TRAINING_ITERATIONS, COMPARISON_ITERATION, selected_scenes


def build_plan(settings):
    run=settings['run']
    gpus=list(settings.get('gpus',[]))
    if len(set(gpus))!=len(gpus) or any(not str(g).isdigit() for g in gpus):
        raise ValueError('Parallel GPU indices must be distinct nonnegative integers.')
    if not run or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run):raise ValueError('Invalid run ID.')
    if settings['training_iterations'] not in (COMPARISON_ITERATION,TRAINING_ITERATIONS) or (settings['comparison_iteration'],settings['seed'])!=(COMPARISON_ITERATION,42):
        raise ValueError('Use the frozen 15k trajectory or its exact 3k prefix, with seed 42.')
    if tuple(settings['methods'])!=METHODS:raise ValueError('Each comparison covers all four initializers.')
    artifact=run_directory('Part1',run)/'work'
    jobs=[]
    for scene in selected_scenes(settings.get('datasets','course'),settings['split']):
        manifest=Path(settings['manifests'].get(scene,MANIFESTS[scene]))
        for method in METHODS:
            work=artifact/scene/method
            init=work/'initialization';model=work/'model'
            initialize=[sys.executable,'-B','-m','Part1.Tools.models.initialization.initialize','--root',str(PROJECT),
                        '--scene',str(manifest),'--method',method,'--output',str(init),'--seed','42']
            if method=='colmap':
                initialize+=['--quadratic-overlap']
                if scene=='dl3dv-2':initialize+=['--loop-endpoints','10']
            train=[sys.executable,'-B','-m','Part1.Tools.models.gaussians','--manifest',str(manifest),
                   '--initialization',str(init),'--output',str(model),'--iterations',str(TRAINING_ITERATIONS),
                   '--stop-after',str(settings['training_iterations']),'--seed','42']
            evaluate=[sys.executable,'-B','-m','Part1.Tools.metrics.evaluation','--manifest',str(manifest),
                      '--initialization',str(init),'--model',str(model),'--iteration','3000','--split',settings['split']]
            jobs.append({'scene':scene,'method':method,'manifest':str(manifest),
                         'manifest_sha256':digest(manifest) if manifest.exists() else None,
                         'initialization':str(init),'model':str(model),
                         'commands':{'initialize':initialize,'train':train,'evaluate':evaluate}})
    sources={str(p.relative_to(PROJECT)):digest(p) for p in (PROJECT/'Part1/Tools').rglob('*.py')
             if 'Assets' not in p.relative_to(PROJECT/'Part1/Tools').parts}
    sources.update({str(p.relative_to(PROJECT)):digest(p) for p in environment_sources()})
    return {'run':run,'training_iterations':settings['training_iterations'],'comparison_iteration':COMPARISON_ITERATION,'seed':42,'split':settings['split'],'jobs':jobs,
            'source_sha256':sources,'result':str(run_directory('Part1',run)),
            'output':str(PROJECT/'Part1/Output'),'gpu':settings['gpu'],'gpus':gpus}


def execute(plan,stage,resume=False,generate_outputs=True):
    import fcntl
    configure_pretrained()
    destination=Path(plan['result']);destination.parent.mkdir(parents=True,exist_ok=True)
    with (destination.parent/(plan['run']+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        saved=destination/'plan.json'
        if saved.exists():
            if not resume or read_json(saved)!=plan:raise ValueError('Use --resume with identical inputs/settings for this run.')
        else:write_json(saved,plan)
        stages=('initialize','train','evaluate') if stage=='all' else (stage,)
        def run_job(job,gpu):
            if job['manifest_sha256'] is None:raise FileNotFoundError('Prepare the scene manifest first: '+job['manifest'])
            if digest(job['manifest'])!=job['manifest_sha256']:raise ValueError('Input manifest changed.')
            for operation in stages:
                receipt=destination/'jobs'/job['scene']/job['method']/(operation+'.json')
                if receipt.exists():
                    saved_receipt=read_json(receipt)
                    if any(not Path(p).is_file() or digest(p)!=h for p,h in saved_receipt['artifacts'].items()):
                        raise ValueError('A completed stage artifact changed.')
                    continue
                if any(digest(PROJECT/p)!=h for p,h in plan['source_sha256'].items()):
                    raise ValueError('Implementation changed during the experiment.')
                command=[sys.executable,'-B','-m','Part1.Tools.execution.gpu_guard','--wait','--gpu',str(gpu),'--',*job['commands'][operation]]
                receipt.parent.mkdir(parents=True,exist_ok=True)
                environment={**os.environ,'P4_ROOT':str(PROJECT),'P4_ENV':sys.prefix,'PYTHONDONTWRITEBYTECODE':'1',
                             'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4'}
                print(f"{operation}: {job['scene']}/{job['method']}",flush=True)
                with receipt.with_suffix('.log').open('a') as log:
                    result=subprocess.run(command,cwd=PROJECT,env=environment,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(f'Job failed; inspect {receipt.with_suffix(".log")}.')
                artifacts = {
                    'initialize': [Path(job['initialization'])/n for n in ('cameras.json','points.ply','runtime.json')],
                    'train': [Path(job['model'])/'training_protocol.json',Path(job['model'])/'training_status.json',
                              *[Path(job['model'])/'point_cloud'/f'iteration_{i}'/name
                                for i in sorted({COMPARISON_ITERATION,plan['training_iterations']})
                                for name in ('point_cloud.ply','timing.json')],
                              *sorted((Path(job['model'])/'validation').glob('iteration_*.json'))],
                    'evaluate': [Path(job['model'])/'evaluation'/f"{plan['split']}_3000"/'metrics.json'],
                }[operation]
                write_json(receipt,{'command':job['commands'][operation],'complete':True,
                                    'artifacts':{str(p):digest(p) for p in artifacts}})
        devices=plan.get('gpus') or [plan['gpu']]
        def run_group(index):
            for job in plan['jobs'][index::len(devices)]:
                run_job(job,devices[index])
        if len(devices)==1:
            run_group(0)
        else:
            # Each worker owns a device queue; only the coordinator merges CSVs.
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                list(pool.map(run_group,range(len(devices))))
        if stage in ('all','evaluate'):
            source=collect_part1(plan)
            if plan['split'] == 'test':
                from Part1.Tools.records.checkpoints import retain_part1
                for job in plan['jobs']:
                    retain_part1(job['scene'], job['method'], job['model'],
                                 job['initialization'], job['manifest'])
            if generate_outputs and plan["split"] == "test":
                from Part1.Evaluation.generate import generate
                generate(source,Path(plan['output']))
    return 0


def prepare(settings, dry_run=False):
    """Prepare each scene once, including the fixed Waymo reference correction."""
    from Part1.Tools.data.course import prepare_scene
    source = Path(settings['data_source']).resolve()
    jobs = [(scene,PROJECT/'Data'/scene/'Prepared') for scene in selected_scenes(settings.get('datasets','course'),settings['split'])]
    if dry_run:
        print(json.dumps({'writes':False, 'training_started':False, 'source':str(source),
                         'prepared_manifests':[str(MANIFESTS[s]) for s,_ in jobs]}, indent=2))
        return 0
    for scene, destination in jobs:
        if scene.startswith('mip360-'):
            from Part1.Tools.data.references import export_prepared_manifest
            export_prepared_manifest(scene)
            continue
        prepare_scene(scene, source, destination, split_policy='fixed-holdout', val_mod10=8,
                      sparse_stride=10 if scene=='waymo-405841' else 30)
    return 0
