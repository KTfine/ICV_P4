"""Run the frozen main comparison, component ablations, or publication exports."""
from pathlib import Path
import argparse
import copy
import json
import sys
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

EXPERIMENT={
    'suite':'comparison',             # comparison | ablation | all
    'run':'paper_1',
    'r0_run':'tuned',                 # shared Checkpoint/Part2/<scene>/tuned/sparse scenes
    'evaluation_split':'test',        # test: all five scenes; validation: course scenes
    'seeds':[42],                    # frozen paper seed
    'gpu':'auto',                    # only an idle GPU is accepted
    'generate_outputs':True,
    'wait_for_gpu':False,             # wait for idle hardware between jobs
    'minimum_free_gb':32,             # preserve headroom on the shared filesystem
}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',action='store_true',help='Generate figures and tables from the current Result CSVs; no training.')
    parser.add_argument('--suite',choices=('comparison','ablation','all'))
    parser.add_argument('--run')
    parser.add_argument('--r0-run',help='Use tuned for the retained R0, or require a matching source run ID.')
    parser.add_argument('--prepare-r0',action='store_true',help='Train/reuse the five tuned Sparse R0 scenes through Part 2.')
    parser.add_argument('--evaluation-split',choices=('test','validation'))
    parser.add_argument('--gpu')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--wait-for-gpu',action='store_true')
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.report:
        if args.dry_run:
            print(json.dumps({'mode':'report','writes':False,'training_started':False,'source':'Part3/Result'}))
            return 0
        from Part3.Tools.records.reporting import refresh
        result=refresh(plots=not args.no_plots)
        from Part1.Evaluation.project_readme import build
        build()
        print(json.dumps(result,indent=2))
        return 0
    from Part3.Tools.execution.experiment import build_plan, execute, worker
    if args.worker:
        return worker(json.loads(args.worker.read_text()))
    settings=copy.deepcopy(EXPERIMENT)
    for k in ('suite','run','r0_run','evaluation_split','gpu'):
        value=getattr(args,k)
        if value is not None:settings[k]=value
    if args.wait_for_gpu:settings['wait_for_gpu']=True
    if args.no_plots:settings['generate_outputs']=False
    try:
        from Part1.Tools.configs.paths import component
        source_run = component(settings['r0_run'])
        if source_run.isdigit() and int(source_run) <= 0:
            raise ValueError('Numeric r0_run must be positive.')
        if args.prepare_r0:
            from Part3.Tools.execution.r0 import prepare
            print(json.dumps(prepare(settings['r0_run'],settings['gpu'],dry_run=args.dry_run),indent=2))
            return 0
        if args.plot_only:
            from Part3.Tools.configs.settings import ROOT
            from Part3.Evaluation.generate import generate
            if args.dry_run:
                print(json.dumps({'mode':'plot_only','run':settings['run'],'writes':False}));return 0
            generate(ROOT/'Result',ROOT/'Output');return 0
        plan=build_plan(settings,allow_missing_sources=args.dry_run)
        if args.dry_run:
            print(json.dumps({'training_started':False,'writes':False,'suite':settings['suite'],
                'missing_r0':plan['missing_r0'],
                'scenes':plan['scenes'],'arms':plan['arms'],'jobs':len(plan['jobs']),
                'reported_cases':sum(j['publish_result'] for j in plan['jobs']),
                'target_preparation_jobs':sum(not j['publish_result'] for j in plan['jobs']),
                'reused_jobs':sum('reuse' in j for j in plan['jobs']),
                'new_gpu_jobs':sum('reuse' not in j for j in plan['jobs']),
                'inputs':{j['scene']:len(j['inputs']) for j in plan['jobs']},
                'test_or_validation_counts':{j['scene']:len(j['eval_ids']) for j in plan['jobs']},
                'real_only_control':plan['real_only_control']},indent=2));return 0
        return execute(plan,args.resume)
    except (ValueError,OSError,RuntimeError,KeyError) as error:parser.error(str(error))

if __name__=='__main__':
    raise SystemExit(main())
