"""Edit EXPERIMENT here; implementation and record collection live in Tools."""
from pathlib import Path
import argparse
import copy
import json
import sys
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
EXPERIMENT={'run':'paper_1','stage':'all','training_iterations':15000,'comparison_iteration':3000,'seed':42,
            'datasets':'all',
            'methods':['colmap','vggt','omega','da3'],'manifests':{},'split':'test','gpu':'auto','gpus':[],
            'generate_outputs':True, 'data_source':str(Path(__file__).resolve().parents[1]/'Data')}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    parser.add_argument('--datasets',choices=('all','course','bonus'))
    parser.add_argument('--training-iterations',type=int,choices=(3000,15000),help='Stop at the 3k comparison checkpoint or complete the 15k trajectory; learning-rate schedules stay frozen.')
    parser.add_argument('--report',action='store_true',help='Generate figures and tables from the current Result CSVs.')
    parser.add_argument('--stage',choices=('restore-release','evaluate-release','prepare','initialize','train','evaluate','all','plot'))
    parser.add_argument('--split',choices=('val','test'))
    parser.add_argument('--gpu')
    parser.add_argument('--gpus',nargs='+',help='Optional distinct GPU indices; each executes independent scene/method jobs under the same frozen plan.')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--wait-for-gpu',action='store_true',help='Wait for an idle GPU when evaluating released checkpoints')
    args=parser.parse_args(argv);s=copy.deepcopy(EXPERIMENT)
    if args.report:s['stage']='plot'
    for k in ('run','stage','split','gpu','gpus','datasets','training_iterations'):
        if getattr(args,k) is not None:s[k]=getattr(args,k)
    from Part1.Tools.execution.experiment import build_plan, execute, PROJECT
    try:
        if s['stage'] in ('restore-release','evaluate-release'):
            from Part1.Tools.execution.checkpoints import restore, evaluate
            result=restore(dry_run=args.dry_run) if s['stage']=='restore-release' else evaluate(
                gpu=s['gpu'],wait=args.wait_for_gpu,plots=not args.no_plots,dry_run=args.dry_run)
            print(json.dumps(result,indent=2));return 0
        if s["stage"] == "prepare":
            from Part1.Tools.execution.experiment import prepare
            return prepare(s,args.dry_run)
        if s['stage']=='plot':
            from Part1.Evaluation.generate import generate
            if not args.dry_run:
                generate(PROJECT/'Part1/Result',PROJECT/'Part1/Output')
                from Part1.Evaluation.project_readme import build
                build()
            return 0
        plan=build_plan(s)
        if args.dry_run:
            print(json.dumps({'training_started':False,'writes':False,'jobs':len(plan['jobs']),
                'methods':s['methods'],'training_iterations':s['training_iterations'],'comparison_iteration':s['comparison_iteration'],'result':plan['result'],
                'missing_manifests':sorted({j['manifest'] for j in plan['jobs'] if j['manifest_sha256'] is None})},indent=2));return 0
        return execute(plan,s['stage'],args.resume,s['generate_outputs'] and not args.no_plots)
    except (OSError,ValueError,RuntimeError) as error:parser.error(str(error))

if __name__=='__main__':raise SystemExit(main())
