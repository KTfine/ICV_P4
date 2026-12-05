"""Prepare native Part 1 split images from the shared Original camera reference.

Only Waymo is warped. Its stored C2W poses are already corrected and are never
transformed again. Derived experiment manifests live outside Data.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from Part1.Tools.data.layout import DATA, SCENES, link
from Part1.Tools.data.references import read_cameras, prepared_manifest, export_prepared_manifest, digest
from Part1.Tools.data.geometry import centered_undistortion
from Part1.Tools.data.splits import validate_split_isolation


def prepare_scene(scene, source_root=DATA, output_root=None, *, split_policy='fixed-holdout',
                  val_mod10=8, sparse_stride=None):
    if Path(source_root).resolve() != DATA.resolve():
        raise ValueError('All parts read the shared project Data directory.')
    destination = DATA / scene / 'Prepared'
    if output_root is not None and Path(output_root).resolve() != destination.resolve():
        raise ValueError('Prepared images belong in Data/<scene>/Prepared.')
    if not scene.startswith('mip360-'):
        expected_stride = 10 if scene == 'waymo-405841' else 30
        if split_policy != 'fixed-holdout' or val_mod10 != 8 or sparse_stride not in (None, expected_stride):
            raise ValueError('Do not change the frozen partition during data preparation.')
    _, originals = read_cameras(scene)
    _, prepared = read_cameras(scene, 'prepared')
    from Part1.Tools.data.protocol import inventory
    frames,_,_=inventory(scene)
    validate_split_isolation(frames)
    if scene == 'waymo-405841':
        import cv2
        cv2.setNumThreads(4)
        first = next(iter(originals.values()))
        K, mx, my = centered_undistortion(np.asarray(first['K']), np.asarray(first['distortion']),
                                        (first['width'], first['height']))
        if K.tolist() != next(iter(prepared.values()))['K']:
            raise ValueError('Waymo Prepared intrinsics differ from the frozen undistortion.')
    partitions={'train':'Train','val':'Validation','test':'Test'}
    for frame in frames:
        if frame['split']=='excluded':continue
        source=DATA/scene/'Original'/frame['name']
        target=destination/partitions[frame['split']]/frame['name']
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            if scene=='waymo-405841':
                image=cv2.imread(str(source),cv2.IMREAD_COLOR)
                result=cv2.remap(image,mx,my,cv2.INTER_LINEAR)
                ok,encoded=cv2.imencode('.png',result,[cv2.IMWRITE_PNG_COMPRESSION,3])
                if not ok:raise RuntimeError('Could not encode prepared Waymo image.')
                temporary=target.with_suffix('.partial');temporary.write_bytes(encoded.tobytes());temporary.replace(target)
            else:link(source,target)
        if not target.resolve().is_relative_to(DATA):raise ValueError('Prepared image escapes Data.')
    manifest=prepared_manifest(scene)
    path = export_prepared_manifest(scene)
    summary = {'scene': scene, 'scene_json': str(path), 'sha256': digest(path),
               'split_counts': manifest['split_counts'], 'excluded_count': manifest['excluded_count']}
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', choices=SCENES, action='append')
    args = parser.parse_args()
    for scene in args.scene or SCENES:
        prepare_scene(scene)


if __name__ == '__main__':
    main()
