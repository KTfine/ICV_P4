"""Build reusable tuned Sparse R0 scenes using the Part 2 training implementation."""
from pathlib import Path
import fcntl
from Part1.Tools.configs.paths import part2_directory
from Part1.Tools.data.layout import reference_path
from Part2.Tools.configs.settings import resolve_configuration, preset_parameters, UPSTREAM_COMMIT
from Part2.Tools.data.dataset import read_split, scene_rgb_dir, file_hash
from Part2.Tools.execution.runtime import CACHE, verify_source
from Part2.Tools.metrics.evaluation import EVALUATION_ID
from Part3.Tools.configs.settings import ALL_SCENES


def build_record(scene, run, split='test', gpu=0):
    upstream = verify_source(CACHE / 'upstream/i3dgs', UPSTREAM_COMMIT)
    parameters = resolve_configuration(upstream, preset_parameters('tuned'))
    data = read_split(scene, evaluation_split=split)
    reference = reference_path(scene)
    from Part2.Tools.execution.experiment import implementation_hash
    from Part2.Tools.data.dataset import PART2
    return {**data, 'model': 'i3dgs', 'dataset': scene, 'setting': 'sparse',
            'round': run, 'seed': 42, 'parameters': parameters,
            'input_ids': data['sparse_train_ids'], 'rgb_dir': str(scene_rgb_dir(scene)),
            'evaluation_id': EVALUATION_ID, 'reference_file': str(reference),
            'reference_sha256': file_hash(reference), 'implementation_sha256': implementation_hash(),
            'adapter_sha256': file_hash(PART2 / 'Tools/models/i3dgs.py'),
            'upstream_dir': str(upstream), 'gpu': gpu, 'save_all_renders': True,
            'artifact_dir': str(CACHE / 'experiments/i3dgs' / str(run) / 'sparse' / scene),
            'checkpoint_dir': str(CACHE / 'experiments/i3dgs' / str(run) / 'sparse' / scene / 'model'),
            'preset': 'tuned'}


def prepare(run, gpu, *, dry_run=False):
    """Reuse verified completed scenes; create every missing five-scene R0."""
    from Part3.Tools.data.dataset import load_source
    from Part3.Tools.configs.settings import make_config
    from Part2.Tools.execution.experiment import run_worker
    records = [build_record(scene, run, gpu=gpu) for scene in ALL_SCENES]
    actions = []
    for record in records:
        path = part2_directory('tuned', 'sparse', record['dataset'])
        exists = (path / 'training.json').is_file()
        if exists:
            source = load_source(record['dataset'], make_config('tuned_i3dgs', record['dataset'], source_run=run))
            if source['record']['parameters'] != record['parameters']:
                raise ValueError('Existing R0 does not use the tuned Part 2 recipe.')
        actions.append({'dataset': record['dataset'], 'action': 'reuse' if exists else 'train',
                        'checkpoint': str(path), 'inputs': len(record['input_ids'])})
    if dry_run:
        return {'writes': False, 'training_started': False, 'r0_run': run, 'jobs': actions}
    locks = CACHE / 'locks'
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / 'i3dgs-experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for record, action in zip(records, actions):
            if action['action'] == 'reuse':
                continue
            workspace = Path(record['artifact_dir'])
            if workspace.exists() or Path(record['checkpoint_dir']).exists():
                raise FileExistsError('An incomplete R0 exists; choose another run ID or remove that failed run first.')
            workspace.parent.parent.mkdir(parents=True, exist_ok=True)
            request = workspace.parent.parent / f"sparse__{record['dataset']}.json"
            run_worker(record, request, timeout=7200)
            from Part2.Tools.records.checkpoints import retain
            retain(record)
            load_source(record['dataset'], make_config('tuned_i3dgs', record['dataset'], source_run=run))
    return {'r0_run': run, 'complete': True, 'jobs': actions}
