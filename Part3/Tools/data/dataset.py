"""Reuse the frozen Part 2 Sparse protocol and separate training from scoring."""
from Part1.Tools.data.layout import reference_path, rgb_directory
from pathlib import Path
import importlib
from Part3.Tools.records.storage import read_json, digest

def part2_modules():
    modules = {
        'dataset': 'data.dataset', 'runtime': 'execution.runtime',
        'config': 'configs.settings', 'cameras': 'data.cameras',
        'models': 'models.i3dgs', 'evaluation': 'metrics.evaluation',
    }
    return {name: importlib.import_module('Part2.Tools.' + module) for name, module in modules.items()}


def source_checkpoint(scene, config):
    from Part1.Tools.configs.paths import part2_directory
    return part2_directory('tuned', 'sparse', scene)


def load_source(scene, config):
    import numpy as np
    p2 = part2_modules()
    checkpoint = source_checkpoint(scene, config)
    receipt = read_json(checkpoint / 'training.json')
    if str(config['source_run']) != 'tuned' and str(receipt.get('source_run')) != str(config['source_run']):
        raise ValueError('The retained R0 belongs to a different run; use the current tuned scene or retrain it.')
    expected = p2['config'].resolve_configuration(
        p2['runtime'].CACHE / 'upstream/i3dgs', p2['config'].preset_parameters('tuned'))
    if receipt['parameters'] != expected:
        raise ValueError('R0 must use the tuned Part 2 numerical recipe.')
    split = p2['dataset'].read_split(scene,
                                    evaluation_split=config['evaluation_split'])
    canonical_reference = reference_path(scene)
    record = {**split, 'dataset': scene, 'setting': 'sparse', 'seed': receipt['seed'],
              'parameters': receipt['parameters'], 'input_ids': split['sparse_train_ids'],
              'rgb_dir': str(rgb_directory(scene)), 'reference_file': str(canonical_reference),
              'reference_sha256': digest(canonical_reference),
              'evaluation_id': p2['evaluation'].EVALUATION_ID,
              'round': config['source_run'], 'save_all_renders': True}
    for key in ('dataset', 'setting', 'seed', 'input_ids', 'dataset_sha256',
                'partition_sha256', 'selection_protocol_id', 'reference_sha256'):
        if record[key] != receipt[key]:
            raise ValueError(f'R0 training inputs/protocol changed: {scene}/{key}')
    if receipt['seed'] != config['seed']:
        raise ValueError('R0 and continuation seeds differ.')
    p2['dataset'].validate_recorded_selection(record, scene)
    forbidden = set(record['val_ids'] + record['test_ids'] + record['excluded_ids'])
    if set(record['input_ids']) & forbidden:
        raise ValueError('Held-out input leakage.')
    source_hashes = {name: digest(checkpoint / name) for name in ('metadata.json', 'hierarchy.ply')}
    if source_hashes != receipt['checkpoint_sha256']:
        raise ValueError('R0 checkpoint changed after training.')
    metadata = read_json(checkpoint / 'metadata.json')
    poses = {Path(f['info']['name']).stem: np.linalg.inv(np.asarray(f['Rt'], dtype=float)).tolist()
             for f in metadata['keyframes']}
    if not set(poses) <= set(record['input_ids']):
        raise ValueError('A source camera does not belong to Sparse training.')
    return {'record': record, 'checkpoint': checkpoint, 'metadata': metadata, 'poses': poses,
            'source_hashes': source_hashes, 'receipt': receipt}


def training_views(source):
    import numpy as np
    p2 = part2_modules()
    record, metadata = source["record"], source["metadata"]
    width, height = metadata["config"]["width"], metadata["config"]["height"]
    focal = metadata["config"]["f"]
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=np.float32)
    views = []
    # Registered training cameras only. Unregistered Sparse frames remain part
    # of R0's reconstruction history but have no reliable fixed update camera.
    for image_id in record["input_ids"]:
        if image_id not in source["poses"]:
            continue
        image, _ = p2["dataset"].prepare_rgb(record["dataset"], record["rgb_dir"], image_id)
        if image.size != (width, height):
            raise ValueError("Training image preprocessing differs from the source checkpoint.")
        views.append({"id": image_id, "image": image, "K": K.copy(),
                      "c2w": np.array(source["poses"][image_id], dtype=np.float32),
                      "width": width, "height": height})
    return views
