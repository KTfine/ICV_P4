"""One image store shared by Parts 1, 2 and 3; policies stay with the code."""
from pathlib import Path
import argparse
import json
import os

PROJECT = Path(__file__).resolve().parents[3]
DATA = PROJECT / 'Data'
from Part1.Tools.configs.paths import PART1_RUNTIME
DERIVED = PART1_RUNTIME / 'data'
SCENES = {
    'waymo-405841': ('data/405841', '.png'),
    'dl3dv-2': ('data/DL3DV-2', '.png'),
    're10k-1': ('data/Re10k-1', '.png'),
    'mip360-counter': ('data/extra/mipnerf360/counter', '.JPG'),
    'mip360-garden': ('data/extra/mipnerf360/garden', '.JPG'),
}


def reference_path(scene):
    from Part1.Tools.data.references import scoring_reference
    return scoring_reference(scene)


def rgb_directory(scene):
    return DATA / scene / 'Original'


def selection(scene):
    from Part1.Tools.data.protocol import selection as derive
    return derive(scene)


def link(target, destination):
    """Create a portable relative view; never replace a conflicting data entry."""
    target, destination = Path(target), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() and destination.resolve() == target.resolve():
            return
        raise FileExistsError(f'Unexpected existing data entry: {destination}')
    destination.symlink_to(os.path.relpath(target, destination.parent), target_is_directory=target.is_dir())


def organize():
    snapshots = {scene: selection(scene) for scene in SCENES}
    rows = []
    for scene, split in snapshots.items():
        suffix = SCENES[scene][1]
        groups = {'Train': split['full_train_ids'], 'Test': split['test_ids']}
        if split['val_ids']:
            groups['Validation'] = split['val_ids']
        for partition, ids in groups.items():
            for image_id in ids:
                link(rgb_directory(scene)/(image_id+suffix), DATA/scene/'Full'/partition/(image_id+suffix))
        for image_id in split['sparse_train_ids']:
            link(DATA/scene/'Full/Train'/(image_id+suffix), DATA/scene/'Sparse/Train'/(image_id+suffix))
        for partition in groups:
            if partition != 'Train':
                link(DATA/scene/'Full'/partition, DATA/scene/'Sparse'/partition)
        rows.append({'dataset': scene, 'full_train': len(split['full_train_ids']),
                     'sparse_train': len(split['sparse_train_ids']), 'validation': len(split['val_ids']),
                     'test': len(split['test_ids']), 'excluded': len(split['excluded_ids'])})
    return rows


def verify():
    from Part1.Tools.data.references import prepared_manifest, read_cameras, scoring_reference, digest
    for scene in SCENES:
        split = selection(scene)
        root = DATA/scene
        if {p.name for p in root.iterdir()} != {'Original','Prepared','Full','Sparse',
                                               'reference_original.json','reference_prepared.json'}:
            raise ValueError(f'Unexpected data layout: {scene}')
        read_cameras(scene)
        read_cameras(scene, 'prepared')
        scoring_reference(scene)
        suffix = SCENES[scene][1]
        for mode in ('Full', 'Sparse', 'Prepared'):
            mode_key = 'sparse' if mode == 'Sparse' else 'full'
            expected_groups = {'Train','Test'} | ({'Validation'} if split['val_ids'] else set())
            if {p.name for p in (root/mode).iterdir()} != expected_groups:
                raise ValueError(f'Unexpected partition directories: {root/mode}')
            for partition, ids in [('Train', split[f'{mode_key}_train_ids']),
                                   ('Test', split['test_ids']), ('Validation', split['val_ids'])]:
                if not ids:
                    continue
                directory = root/mode/partition
                if {p.name for p in directory.iterdir()} != {i+suffix for i in ids}:
                    raise ValueError(f'Unexpected split inventory: {directory}')
                for image_id in ids:
                    path = directory/(image_id+suffix)
                    if not path.resolve(strict=True).is_relative_to(DATA):
                        raise ValueError('An image escapes the shared Data tree.')
                    if mode != 'Prepared' and path.resolve() != (rgb_directory(scene)/(image_id+suffix)).resolve():
                        raise ValueError('Split view no longer resolves to the original image.')
        for frame in prepared_manifest(scene)['frames']:
            if digest(frame['image_path']) != frame['image_sha256']:
                raise ValueError(f'Prepared image bytes changed: {scene}/{frame["name"]}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps({'verified': verify()} if args.verify else organize(), indent=2))


if __name__ == '__main__':
    main()
