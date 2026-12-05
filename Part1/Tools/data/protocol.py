"""Executable shared split rules; image lists are derived from Data, never hand-maintained."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

from Part1.Tools.data.layout import DATA, rgb_directory
from Part1.Tools.data.splits import image_integrity, assign_splits, split_protocol

SCENES = {
    'waymo-405841': (199, 10, (159, 20, 20, 0)),
    'dl3dv-2': (306, 30, (245, 30, 31, 0)),
    're10k-1': (279, 30, (185, 28, 28, 38)),
    'mip360-counter': (240, 10, (210, 0, 30, 0)),
    'mip360-garden': (185, 10, (161, 0, 24, 0)),
}
COURSE_PROTOCOL = 'fixed-holdout-uniform-executable-v1'
MIP_PROTOCOL = 'mip360-spatial-uniform-executable-v1'


def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def files(scene):
    if scene not in SCENES:
        raise ValueError(f'Unknown scene: {scene}')
    paths = sorted(p for p in rgb_directory(scene).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))
    if len(paths) != SCENES[scene][0]:
        raise ValueError(f'Unexpected Original image count: {scene}')
    return paths


def inventory(scene):
    paths = files(scene)
    signature = tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths)
    return _inventory(scene,signature)


@lru_cache(maxsize=8)
def _inventory(scene, signature):
    frames = [{'frame_id':i,'name':Path(path).name,**image_integrity(path)}
              for i,(path,_,_) in enumerate(signature)]
    rule = (split_protocol('llff-holdout') if scene.startswith('mip360-') else
            split_protocol('fixed-holdout',8,SCENES[scene][1]))
    assigned, audit = assign_splits(frames,rule)
    counts = tuple(sum(f['split']==group for f in assigned) for group in ('train','val','test','excluded'))
    if counts != SCENES[scene][2]:
        raise ValueError(f'Data no longer matches the documented split counts: {scene}/{counts}')
    return assigned,rule,audit


def midpoint(frames, ids):
    ranks = {Path(f['name']).stem:f['frame_id'] for f in frames}
    center2 = min(ranks.values())+max(ranks.values())
    return min(ids,key=lambda name:(abs(2*ranks[name]-center2),ranks[name]))


def selection(scene):
    frames,rule,_ = inventory(scene)
    groups = {name:[Path(f['name']).stem for f in frames if f['split']==group]
              for name,group in (('full_train_ids','train'),('val_ids','val'),('test_ids','test'),('excluded_ids','excluded'))}
    if scene.startswith('mip360-'):
        import numpy as np
        from Part1.Tools.data.references import read_cameras
        from Part2.Tools.data.sampling import select_spatial
        _,cameras = read_cameras(scene)
        train = set(groups['full_train_ids'])
        poses = {name:np.asarray(camera['c2w']) for name,camera in cameras.items() if name in train}
        if set(poses)!=train:
            raise ValueError('Training reference cameras are incomplete for authorized spatial sampling.')
        count = sum(f['frame_id']%10==1 for f in frames)
        sparse,sampling = select_spatial(poses,count)
        protocol = MIP_PROTOCOL
    else:
        stride=SCENES[scene][1]
        sparse=[Path(f['name']).stem for f in frames if f['frame_id']%stride==0]
        sampling={'algorithm':'original-rank-uniform-stride','stride':stride,'offset':0}
        protocol=COURSE_PROTOCOL
    if not set(sparse)<set(groups['full_train_ids']):
        raise ValueError('Sparse must be a strict training subset without held-out replacements.')
    pixels={Path(f['name']).stem:f['image_pixel_sha256'] for f in frames}
    if len({pixels[name] for name in sparse})!=len(sparse):
        raise ValueError('Sparse contains duplicate RGB content.')
    contents={Path(f['name']).stem:f['image_sha256'] for f in frames}
    identity={'dataset':scene,'selection_protocol_id':protocol,'rule':rule,**groups,'sparse_train_ids':sparse}
    preview=midpoint(frames,groups['test_ids'])
    return {**identity,'partition_sha256':object_hash(identity),'dataset_sha256':object_hash(contents),
            'preview_image_id':preview,'source_sha256':contents[preview],
            'split_sha256':object_hash(identity),'sparse_selection':sampling}
