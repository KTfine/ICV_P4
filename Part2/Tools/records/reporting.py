"""Merge completed measured cases into the public CSVs and publish render images."""
import csv
import json
import shutil
from pathlib import Path
from Part2.Tools.records import storage
from Part2.Tools.data.dataset import PART2, file_hash, object_hash, validate_recorded_selection
from Part1.Tools.configs.paths import run_directory
from Part1.Tools.records.storage import merge_csv

KEYS = ('dataset', 'preset', 'view_mode', 'stage', 'split', 'seed')


def collect(number, compare_with=None, *, destination=None):
    rows, frames = [], []
    if compare_with is not None:
        from Part2.Tools.metrics.evaluation import compare_runs
        compare_runs(PART2, number, compare_with)
    for run in dict.fromkeys([number] + ([compare_with] if compare_with is not None else [])):
        state = json.loads((run_directory('Part2', run)/'diagnostics.json').read_text())
        if not state['complete']:
            raise ValueError('Only complete paired runs can update the publication CSVs.')
        for mode in storage.SETTINGS:
            scores, _, _, meta = storage.load_run(PART2, mode, run)
            preset = meta['experiment']['preset']
            for scene, row in scores.items():
                base = {'dataset':scene, 'method':'i3dgs', 'preset':preset, 'view_mode':mode,
                    'stage':'final', 'split':row['evaluation_split'], 'seed':meta['seed'], 'source_run':run,
                    'protocol_id':meta['data_protocol']['datasets'][scene]['selection_protocol_id']}
                rows.append({**base, **row})
                work = Path(state['jobs'][f'{mode}/{scene}']['workspace'])
                audit = json.loads((work/'evaluation.json').read_text())
                for item in audit['per_frame_scores']:
                    image_id = item['image_id']
                    selected = image_id == row['preview_image_id']
                    keep = selected or meta['experiment']['saving']['all_rendered_images']
                    render = storage.render_path(scene, image_id, mode, meta)
                    if keep:
                        source = (run_directory('Part2',run)/mode/storage.preview_filename(scene,image_id,mode)
                                  if selected else work/'renders'/(image_id+'.png'))
                        render.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(source, render)
                    frames.append({**base, **item,
                        'render_path':str(render.relative_to(PART2.parent)) if keep else '', 'render_available':keep})
    result = Path(destination) if destination is not None else PART2/'Result'
    merge_csv(result/'main_results.csv', rows, KEYS)
    merge_csv(result/'per_image_metrics.csv', frames, (*KEYS, 'image_id'))
    refresh(source=result, plots=False)
    return result


def publish_completed(number, *, plots=True):
    """Recover reporting from verified completed outputs without changing training."""
    root=run_directory('Part2',number)
    state=json.loads((root/'diagnostics.json').read_text())
    parameters=json.loads((root/'parameters.json').read_text())
    expected={f'{mode}/{scene}' for mode in storage.SETTINGS for scene in parameters['data_protocol']['datasets']}
    if set(state['jobs'])!=expected or state['failures']:
        raise ValueError('Every declared Full/Sparse worker must complete before publication.')
    records = []
    for key,item in state['jobs'].items():
        mode,scene=key.split('/')
        work=Path(item['workspace'])
        record=json.loads((work.parent.parent/f'{mode}__{scene}.json').read_text())
        if object_hash(record)!=item['request_sha256']:
            raise ValueError('Completed request changed.')
        validate_recorded_selection(record,scene)
        if any(file_hash(work/name)!=value for name,value in item['artifact_sha256'].items()):
            raise ValueError('Completed worker output changed.')
        records.append(record)
    experiment = parameters['experiment']
    if experiment['saving']['checkpoints'] and experiment['execution']['mode'] == 'train_evaluate':
        from Part2.Tools.records.checkpoints import retain
        for record in records:
            retain(record)
    storage.save_comparison(number)
    state['complete']=True
    state['publication_implementation_sha256']=file_hash(Path(__file__))
    storage.write_json(root/'diagnostics.json',state,replace=True)
    collect(number)
    return refresh(plots=plots)


def refresh(*, source=None, plots=True):
    """Visualize measured CSVs; derive comparisons in Evaluation without duplicate CSVs."""
    source=Path(source) if source is not None else PART2/'Result'
    with (source/'main_results.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    if plots:
        from Part2.Evaluation.generate import generate
        generate(source,PART2/'Output')
    return {'result':str(source),'main_rows':len(rows),'training_started':False}
