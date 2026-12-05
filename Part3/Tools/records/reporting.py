"""Publish measured Sparse-refinement CSVs and selected qualitative frames."""
import csv
import shutil
from pathlib import Path
from Part3.Tools.configs.settings import ROOT
from Part3.Tools.records.storage import read_json
from Part1.Tools.configs.paths import run_directory
from Part1.Tools.records.storage import merge_csv

KEYS=('dataset','method','stage','split','seed')


def publish(run, *, plots=True, collected=False):
    source=run_directory('Part3',run)
    plan=read_json(source/'plan.json')
    if not collected:
        from Part3.Tools.execution.experiment import collect
        collect(plan)
    destination=ROOT/'Result'
    with (source/'main_results.csv').open() as stream:rows=list(csv.DictReader(stream))
    with (source/'per_image_metrics.csv').open() as stream:frames=list(csv.DictReader(stream))
    wanted={('tuned_i3dgs','R0'),('real_only','R2'),('ours','R1'),('ours','R2'),('tuned_i3dgs_hibs','final')}
    ids={scene:sorted({r['image_id'] for r in frames if r['dataset']==scene}) for scene in plan['scenes']}
    previews={scene:values[(len(values)-1)//2] for scene,values in ids.items()}
    for row in frames:
        original=Path(row['render_path'])
        keep=(row['method'],row['stage']) in wanted and row['image_id']==previews[row['dataset']]
        if keep:
            suffix='' if row['split']=='test' else '__validation'
            path=ROOT/'Output/Images'/row['dataset']/f"{row['method']}__{row['stage']}{suffix}__{row['image_id']}.png"
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(original,path)
            row['render_path']=str(path.relative_to(ROOT.parent))
        else:row['render_path']=''
        row['render_available']=keep
    merge_csv(destination/'main_results.csv',rows,KEYS)
    merge_csv(destination/'per_image_metrics.csv',frames,(*KEYS,'image_id'))
    return refresh(plots=plots)


def refresh(*, plots=True):
    destination=ROOT/'Result'
    with (destination/'main_results.csv').open() as stream:rows=list(csv.DictReader(stream))
    if plots:
        from Part3.Evaluation.generate import generate
        generate(destination,ROOT/'Output')
    return {'result':str(destination),'main_rows':len(rows),'training_started':False}
