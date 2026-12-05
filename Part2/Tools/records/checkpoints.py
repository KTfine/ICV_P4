"""Minimal training provenance stored with a reusable native checkpoint."""
from Part1.Tools.configs.paths import i3dgs_checkpoint, require_model_directory, part2_directory
from Part2.Tools.records.storage import write_json


def save_receipt(record, state, result):
    directory = i3dgs_checkpoint(require_model_directory(record['checkpoint_dir']), record['parameters'])
    fields = ('dataset', 'setting', 'seed', 'parameters', 'input_ids', 'dataset_sha256',
              'partition_sha256', 'selection_protocol_id', 'reference_sha256')
    receipt = {key: record[key] for key in fields}
    receipt['evaluation_split'] = record['evaluation_split']
    receipt['source_run'] = record['round']
    receipt['metrics'] = result['metrics']
    receipt['checkpoint_sha256'] = {}
    from Part2.Tools.data.dataset import file_hash
    for name in ('metadata.json', 'hierarchy.ply'):
        receipt['checkpoint_sha256'][name] = file_hash(directory / name)
    write_json(directory / 'training.json', receipt)


def retain(record):
    from Part1.Tools.records.checkpoints import publish
    directory = i3dgs_checkpoint(record['checkpoint_dir'], record['parameters'])
    preset = record.get('preset', 'tuned' if record['parameters']['adapter']['finetune_epochs'] else 'baseline')
    target = part2_directory(preset, record['setting'], record['dataset'])
    return publish(target, {name: directory / name
                           for name in ('hierarchy.ply', 'metadata.json', 'training.json')})
