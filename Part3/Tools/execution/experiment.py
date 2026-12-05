"""Frozen five-scene comparison and leave-one-component-out experiments."""
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
import signal
from Part3.Tools.configs.settings import (
    ROOT,
    ASSETS,
    SCENES,
    ALL_SCENES,
    COMPARISON_ARMS,
    ABLATION_ARMS,
    make_config,
    target_source_arm,
)
from Part3.Tools.data.dataset import load_source, source_checkpoint, part2_modules
from Part1.Tools.configs.paths import part3_directory, environment_sources, run_directory, archive_directory
from Part3.Tools.records.storage import read_json, write_json, write_csv, digest


def code_identity():
    paths=[ROOT/'run_experiment.py', ROOT.parent/'Part1/Tools/data/layout.py', ROOT.parent/'Part1/Tools/configs/paths.py',
           ROOT.parent/'Part1/Tools/records/storage.py']
    paths.extend(environment_sources())
    paths.extend((ROOT.parent/'Data').glob('*/reference_*.json'))
    paths.extend((ROOT.parent/'Part1/Tools/data').glob('*.py'))
    for base in [ROOT/'Tools',ROOT.parent/'Part2/Tools',ROOT.parent/'Part1/Tools/execution']:
        paths.extend(base.rglob('*.py'))
    return {str(p.relative_to(ROOT.parent)):digest(p) for p in sorted(paths)}


def build_plan(settings, *, allow_missing_sources=False):
    suite=settings['suite']; split=settings['evaluation_split']
    if suite not in ('comparison','ablation','all'):raise ValueError('Unknown suite.')
    if split not in ('test','validation'):raise ValueError('Unknown split.')
    seeds=settings['seeds']
    if seeds != [42]:raise ValueError('The final paper experiments use seed 42.')
    arms=list(COMPARISON_ARMS if suite=='comparison' else ABLATION_ARMS if suite=='ablation' else dict.fromkeys(COMPARISON_ARMS+ABLATION_ARMS))
    scenes=SCENES if split=='validation' else ALL_SCENES
    run=settings['run']
    if not run or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run):
        raise ValueError('Use a nonempty run ID containing letters, numbers, underscores or hyphens.')
    if (archive_directory('Part3')/'Sources/historical'/run).exists():raise FileExistsError('Use a new run ID distinct from historical records.')
    result=run_directory('Part3',run)
    artifacts=ASSETS/'paper'/run
    jobs=[]
    sources={}
    missing_r0=[]
    requested=[(arm,seed,scene) for arm in arms for seed in seeds for scene in scenes]
    scheduled=list(requested)
    for arm,seed,scene in requested:
        if arm in ABLATION_ARMS:
            producer=(target_source_arm(scene),seed,scene)
            if producer not in scheduled:scheduled.append(producer)
    # Producers run first; comparison-only suites include their three course prerequisites.
    scheduled.sort(key=lambda item:item[0]!=target_source_arm(item[2]))
    for arm,seed,scene in scheduled:
        cfg=make_config(arm,scene,split,seed,source_run=settings.get('r0_run','tuned'))
        if arm != 'tuned_i3dgs':
            cfg['checkpoint_dir']=str(part3_directory(arm,scene))
        dependencies=[]
        if arm in ABLATION_ARMS and arm!=cfg['target_source_arm']:
            producer=cfg['target_source_arm']
            cfg['target_plan_dir']=str(result/producer/f'seed{seed}'/scene)
            dependencies=[f'{producer}/seed{seed}/{scene}']
        if scene not in sources:
            receipt=source_checkpoint(scene,cfg)/'training.json'
            if receipt.is_file():
                sources[scene]=load_source(scene,cfg)
            elif allow_missing_sources:
                from Part3.Tools.execution.r0 import build_record
                sources[scene]={'record':build_record(scene,cfg['source_run'],split)}
                missing_r0.append(str(receipt.parent))
            else:
                raise FileNotFoundError(f'R0 is missing: {receipt.parent}. Run Part3/run_experiment.py --prepare-r0 --r0-run {cfg["source_run"]} first.')
        source=sources[scene]
        record=source['record']
        job_id=f'{arm}/seed{seed}/{scene}'
        source_files={record['reference_file']:digest(record['reference_file'])}
        if 'checkpoint' in source:
            source_files.update({str(source['checkpoint']/name):digest(source['checkpoint']/name)
                                 for name in ('metadata.json','hierarchy.ply','training.json')})
        job = {'id':job_id,'scene':scene,'arm':arm,'config':cfg,
            'workspace':str(artifacts/arm/f'seed{seed}'),
            'output':str(result/arm/f'seed{seed}'),
            'inputs':record['input_ids'],'eval_ids':record['eval_ids'],
            'source_files':source_files,'request':str(artifacts/job_id/'job.json'),
            'depends_on':dependencies,'publish_result':(arm,seed,scene) in requested}
        jobs.append(job)
    return {'schema_version':2,'run':run,'settings':settings,'scenes':list(scenes),'arms':arms,
            'missing_r0':missing_r0,'source_sha256':code_identity(),'result':str(result),'artifacts':str(artifacts),'jobs':jobs,
            'target_selection':'Per-round geometric selection by without_artifixer for course scenes and ours for Counter/Garden; matched arms reuse the producer outputs from this run.',
            'protocol':'Frozen sparse RGB, fixed training-only camera alignment, no held-out RGB supervision.',
            'real_only_control':'Same R0, 2x500 updates, two render passes/update, matched LR, extra-loss weight and dropout. Replace generated RGB by a second original registered Sparse image.',
            'hibs':'Independent reconstruction from the same RGBs with official components and the tuned native recipe; no parameter tuning.'}


def worker(job):
    for path,expected in job['source_files'].items():
        if digest(path)!=expected:raise ValueError(f'Frozen source changed: {path}')
    scene=job['scene'];cfg=job['config'];artifact=Path(job['workspace']);output=Path(job['output'])
    artifact.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    # Restart an incomplete job from the same R0, never from a partial optimization state.
    import shutil
    work = artifact/scene
    request = Path(job['request'])
    if request.parent != work or not work.resolve().is_relative_to((ASSETS/'paper').resolve()) or work.is_symlink():
        raise ValueError('The worker workspace must belong to this paper run.')
    if (output/scene/'completion.json').exists():
        raise ValueError('A completed job cannot be overwritten.')
    for child in work.iterdir():
        if child in (request,request.with_suffix('.log')):continue
        if child.is_dir() and not child.is_symlink():shutil.rmtree(child)
        else:child.unlink()
    if (output/scene).exists():
        if (output/scene).is_symlink():raise ValueError('Unexpected public result symlink.')
        shutil.rmtree(output/scene)
    if job['arm']=='tuned_i3dgs_hibs':
        source=load_source(scene,cfg)
        record=copy.deepcopy(source['record']);work=artifact/scene
        record.update(model='HIBS+tuned-i3dgs',artifact_dir=str(work),save_all_renders=True,
                      checkpoint_dir=str(work/'model'),
                      retained_checkpoint_dir=cfg['checkpoint_dir'],
                      provenance={'source_files':job['source_files']})
        from Part3.Tools.execution.hibs import worker as hibs_worker
        write_json(work/'record.json',record)
        part2_modules()['dataset'].materialize_inputs(record,work/'input/images')
        hibs_worker(scene,workspace=work,public=output/scene)
    else:
        from Part3.Tools.execution.pipeline import run_scene
        run_scene(scene,cfg,artifact,output)
    path=output/scene/'results.json'
    if not path.exists():raise RuntimeError('Worker did not publish its scene result.')
    targets={f'targets_R{number}.json':digest(output/scene/f'targets_R{number}.json')
             for number in (1,2)} if job['arm'] in ABLATION_ARMS else {}
    write_json(output/scene/'completion.json',{'result_sha256':digest(path),
        'request_sha256':digest(job['request']),'target_sha256':targets})


def validate_completion(job):
    location=Path(job['output'])/job['scene']
    receipt=read_json(location/'completion.json')
    if receipt['result_sha256']!=digest(location/'results.json') or receipt['request_sha256']!=digest(job['request']):
        raise ValueError('Completed results/request changed.')
    if 'publish_result' in job and job['arm'] in ABLATION_ARMS:
        for number in (1,2):
            name=f'targets_R{number}.json'
            if receipt.get('target_sha256',{}).get(name)!=digest(location/name):
                raise ValueError('Completed target selection changed.')


def collect(plan):
    rows=[];frames=[]
    for job in plan['jobs']:
        location=Path(job['output'])/job['scene'];p=location/'results.json'
        if not p.exists() or not (location/'completion.json').exists():raise RuntimeError(f"Incomplete job: {job['id']}")
        validate_completion(job)
        if not job.get('publish_result',True):continue
        report=read_json(p);cfg=job['config']
        stages=report.get('rounds',{'final':{'metrics':report.get('metrics',{}),
                                          'per_image':report.get('per_image',[]),'timing':{}}})
        expected_stages = {'final'} if job['arm']=='tuned_i3dgs_hibs' else {'R0'} if job['arm']=='tuned_i3dgs' else {'R0','R1','R2'}
        if set(stages)!=expected_stages:raise ValueError(f"Incomplete stages: {job['id']}")
        for stage,values in stages.items():
            images=values['per_image'];ids=[v.get('image_id',v.get('id',v.get('name'))) for v in images]
            if ids!=job['eval_ids']:raise ValueError(f"Evaluation support differs: {job['id']}/{stage}")
            timing=values.get('timing',{});m=values['metrics']
            base={'dataset':job['scene'],'method':job['arm'],'stage':stage,'split':cfg['evaluation_split'],
                  'seed':cfg['seed'],'num_eval_images':len(ids),'num_input_views':len(job['inputs']),
                  'source_run':job.get('reuse',{}).get('source_run',plan['run']),
                  'record_origin':'historical_reuse' if 'reuse' in job else 'new_execution',
                  'experiment_run':plan['run'],'protocol_id':'frozen-i3dgs-paper-v1'}
            row={**base,**{k:m.get(k) for k in ('psnr','ssim','lpips','ate_rmse','rotation_error_deg')},
                'initialization_seconds':timing.get('r0_initialization_seconds',m.get('initialization_seconds')),
                'total_seconds':timing.get('cumulative_seconds',m.get('total_seconds')),
                'generation_seconds':timing.get('generation_seconds',0.),'update_seconds':timing.get('update_seconds',0.),
                'peak_vram_gb':timing.get('peak_vram_gb',m.get('peak_vram_gb')),
                'primitive_count':m.get('gaussian_count',m.get('beta_primitive_count')),
                'had':cfg['components']['had'] if job['arm']!='tuned_i3dgs_hibs' else False,
                'dropout':cfg['components']['dropout'] if job['arm']!='tuned_i3dgs_hibs' else False,
                'artifixer':cfg['components']['artifixer'] if job['arm']!='tuned_i3dgs_hibs' else False}
            rows.append(row)
            render_root=Path(job.get('reuse',{}).get('render_workspace',job['workspace']))/job['scene']/('test' if stage=='final' else stage)/'renders'
            for v in images:
                image_id=v.get('image_id',v.get('id',v.get('name')))
                frames.append({**base,'image_id':image_id,**{k:v[k] for k in ('psnr','ssim','lpips')},
                               'render_path':str(render_root/(str(image_id)+'.png'))})
    root=Path(plan['result'])
    write_csv(root/'main_results.csv',rows);write_csv(root/'per_image_metrics.csv',frames)
    ablations=[row for row in rows if row['method'] in ABLATION_ARMS and row['stage']=='R2']
    if plan['settings']['suite']!='comparison':write_csv(root/'component_ablation.csv',ablations)
    return root


def execute(plan,resume=False):
    destination=Path(plan['result']);manifest=destination/'plan.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with (destination.parent/(plan['run']+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if manifest.exists():
            if not resume:raise FileExistsError('Run exists; use --resume with identical settings.')
            if read_json(manifest)!=plan:raise ValueError('Resume settings, sources or code changed.')
        else:
            if resume:raise FileNotFoundError('Cannot resume a nonexistent run.')
            if destination.exists() or Path(plan['artifacts']).exists():raise FileExistsError('Run directory is already used.')
            write_json(manifest,plan)
        coverage=[{'dataset':j['scene'],'method':j['arm'],'action':'reuse' if 'reuse' in j else 'run',
                   'source_run':j.get('reuse',{}).get('source_run',plan['run']),
                   'reason':'Verified exact retained artifacts' if 'reuse' in j else
                       'Generate target selections required by the comparison' if not j.get('publish_result',True) else
                       'Complete the matched five-scene controls and component ablations'}
                  for j in plan['jobs']]
        write_csv(destination/'coverage.csv',coverage)
        jobs=plan['jobs']
        lookup={job['id']:job for job in jobs}
        def progress(phase, **details):
            write_json(destination/'progress.json',{'phase':phase,'pid':os.getpid(),
                'completed':sum((Path(j['output'])/j['scene']/'completion.json').exists() for j in plan['jobs']),
                'jobs':len(plan['jobs']),'updated_unix':time.time(),**details})
        def interrupted(signum, frame):
            raise KeyboardInterrupt('Queue interrupted')
        signal.signal(signal.SIGTERM,interrupted)
        for job in jobs:
            request=Path(job['request']);complete=Path(job['output'])/job['scene']/'completion.json'
            for dependency in job.get('depends_on',[]):validate_completion(lookup[dependency])
            if complete.exists():
                validate_completion(job)
                continue
            if request.exists() and read_json(request)!=job:raise ValueError('Job changed.')
            write_json(request,job)
            # All CUDA activity is inside an independently guarded child process.
            command=[sys.executable,'-B','-m','Part1.Tools.execution.gpu_guard','--gpu',str(plan['settings']['gpu']),
                     '--',sys.executable,'-B','-m','Part3.run_experiment','--worker',str(request)]
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4'}
            if code_identity()!=plan['source_sha256']:raise RuntimeError('Source code changed during the suite.')
            while True:
                if code_identity()!=plan['source_sha256']:raise RuntimeError('Source code changed while waiting.')
                free_gb=shutil.disk_usage(ASSETS).free/2**30
                if free_gb < plan['settings'].get('minimum_free_gb',32):
                    progress('waiting_for_disk',job=job['id'],free_gb=free_gb)
                    if not plan['settings'].get('wait_for_gpu'):raise RuntimeError('Insufficient free disk for the next job.')
                    time.sleep(30)
                    continue
                progress('running',job=job['id'])
                print('Starting '+job['id'],flush=True)
                with request.with_suffix('.log').open('a') as stream:
                    child=subprocess.Popen(command,cwd=ROOT.parent,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    try:
                        returncode=child.wait()
                    except BaseException:
                        child.terminate()
                        try:child.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            child.kill();child.wait()
                        progress('interrupted',job=job['id'])
                        raise
                if returncode==3 and plan['settings'].get('wait_for_gpu') and '"event": "no_idle_gpu"' in request.with_suffix('.log').read_text().splitlines()[-1]:
                    progress('waiting_for_gpu',job=job['id'])
                    time.sleep(30)
                    continue
                if returncode:
                    progress('incomplete',job=job['id'],returncode=returncode)
                    raise RuntimeError(f"Worker stopped; inspect {request.with_suffix('.log')} and resume unchanged.")
                progress('job_complete',job=job['id'])
                break
        root=collect(plan)
        progress('complete')
        from Part3.Tools.records.reporting import publish
        publish(plan['run'], plots=plan['settings']['generate_outputs'] and plan['settings']['evaluation_split']=='test', collected=True)
        print(f'Completed all {len(plan["jobs"])} jobs: {root}')
    return 0
