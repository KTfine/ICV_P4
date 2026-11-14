"""Deterministic CPU-only image integrity and content-isolated Part 1 splits.

No camera/reference values enter partition assignment. File hashes detect byte
changes; decoded RGB hashes also catch identical pictures with different PNG
compression or metadata. The two hashes are intentionally not interchangeable.
"""
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from pathlib import Path
import struct

from PIL import Image


PIXEL_HASH_ALGORITHM = "sha256(P4_RGB8_V1\\0 + uint32be(width,height) + decoded_RGB8_row_major_bytes)"


def image_integrity(path):
    """Hash one immutable byte snapshot and its decoded RGB pixels."""
    data = Path(path).read_bytes()
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        pixels = image.convert('RGB').tobytes()
    header = b'P4_RGB8_V1\0' + struct.pack('>II', width, height)
    return {'image_sha256': hashlib.sha256(data).hexdigest(),
            'image_pixel_sha256': hashlib.sha256(header + pixels).hexdigest(),
            'width': width, 'height': height}


def split_protocol(policy='fixed-holdout', val_mod10=8, sparse_stride=30):
    if policy == 'llff-holdout':
        if val_mod10 != 8 or sparse_stride != 30:
            raise ValueError('LLFF holdout has no validation or protected sparse-input options')
        return {'version': 1, 'policy': policy,
                'index': 'zero-based lexicographic filename rank',
                'test_stride': 8, 'test_offset': 0,
                'validation': 'none', 'sparse_inputs': 'none',
                'content_key': 'image_pixel_sha256',
                'group_rule': ('every eighth lexicographically sorted filename is test; '
                               'remaining images are train; reject cross-split RGB duplicates; '
                               'no validation or protected sparse inputs'),
                'pixel_hash_algorithm': PIXEL_HASH_ALGORITHM}
    if policy not in ('fixed-holdout', 'content-groups', 'legacy'):
        raise ValueError('Unknown split policy')
    if val_mod10 not in range(10) or val_mod10 == 5:
        raise ValueError('Validation residue must be in 0..9 and differ from test residue 5')
    if not isinstance(sparse_stride, int) or sparse_stride < 1:
        raise ValueError('Sparse stride must be a positive integer')
    rules = {
        'fixed-holdout': ('fixed original modulo val/test IDs; exclude only train members '
                          'whose decoded RGB duplicates heldout; reject val/test or sparse conflicts'),
        'content-groups': ('sparse-member group -> train; otherwise earliest nominal heldout '
                           'member determines val/test; otherwise train'),
        'legacy': 'original modulo split without grouping',
    }
    return {'version': 2 if policy == 'fixed-holdout' else 1,
            'policy': policy, 'index': 'original zero-based time-order rank',
            'val_mod10': val_mod10, 'test_mod10': 5, 'sparse_stride': sparse_stride,
            'sparse_offset': 0, 'content_key': 'image_pixel_sha256',
            'group_rule': rules[policy],
            'pixel_hash_algorithm': PIXEL_HASH_ALGORITHM}


def llff_split_protocol():
    """Frozen P1-only benchmark split: every eighth filename, no validation."""
    return split_protocol('llff-holdout')


def _validate_hashes(frames):
    names, ranks, file_pixels = set(), set(), {}
    for frame in frames:
        if frame['name'] in names or frame['frame_id'] in ranks:
            raise ValueError('Frame names and original ranks must be unique')
        names.add(frame['name']); ranks.add(frame['frame_id'])
        if not isinstance(frame['frame_id'], int) or frame['frame_id'] < 0:
            raise ValueError('Invalid original rank')
        for key in ('image_sha256', 'image_pixel_sha256'):
            value = frame[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'Missing/invalid {key}: {frame["name"]}')
        previous = file_pixels.setdefault(frame['image_sha256'], frame['image_pixel_sha256'])
        if previous != frame['image_pixel_sha256']:
            raise ValueError('Identical file bytes have conflicting decoded pixel hashes')


def validate_split_isolation(frames):
    """Reject active content leakage and unsupported exclusion declarations.

    Excluded frames remain in the manifest as audited source records. They may
    duplicate heldout frames, but cannot enter an active partition or hide an
    arbitrary image: the precise heldout counterpart list must agree with RGB.
    """
    _validate_hashes(frames)
    seen = {key: {} for key in ('image_sha256', 'image_pixel_sha256')}
    heldout_by_pixels = defaultdict(list)
    for frame in frames:
        if frame['split'] in ('val', 'test'):
            heldout_by_pixels[frame['image_pixel_sha256']].append(frame['name'])
    for frame in frames:
        if frame['split'] == 'excluded':
            expected_names = sorted(heldout_by_pixels[frame['image_pixel_sha256']])
            if (frame.get('nominal_split') != 'train' or
                    frame.get('exclusion_reason') != 'duplicate_of_heldout' or
                    frame.get('sparse_input') is not False or not expected_names or
                    frame.get('duplicate_of_heldout_names') != expected_names):
                raise ValueError(f'Invalid heldout-duplicate exclusion: {frame["name"]}')
            continue
        if frame['split'] not in ('train', 'val', 'test'):
            raise ValueError('Invalid partition')
        for key, partitions in seen.items():
            previous = partitions.setdefault(frame[key], frame['split'])
            if previous != frame['split']:
                raise ValueError(f'Content crosses split boundaries ({key}): {frame["name"]}')


def assign_splits(frames, protocol):
    """Return new frame dictionaries and a transparent content-group audit.

    Fixed-holdout keeps every original frame record and all uniform heldout IDs;
    only training duplicates of heldout are excluded from active use.
    LLFF holdout requires filename-sorted inputs and reserves ranks 0, 8, 16, ...
    for testing. It never moves or excludes duplicate frames to change that split.
    The legacy option is diagnostic compatibility only: it is still rejected if
    it would place the same image content in different partitions.
    """
    llff_holdout = protocol['policy'] == 'llff-holdout'
    expected = (split_protocol('llff-holdout') if llff_holdout else
                split_protocol(protocol['policy'], protocol['val_mod10'], protocol['sparse_stride']))
    if protocol != expected or (llff_holdout and any(
            type(protocol[key]) is not type(value) for key, value in expected.items())):
        raise ValueError('Unsupported or modified split protocol')
    _validate_hashes(frames)
    if [f['frame_id'] for f in frames] != list(range(len(frames))):
        raise ValueError('All original ranks must be present in unchanged time order')
    if llff_holdout:
        names = [f['name'] for f in frames]
        if any(not isinstance(name, str) for name in names) or names != sorted(names):
            raise ValueError('LLFF holdout requires lexicographically sorted filenames')
        if any(type(f['frame_id']) is not int for f in frames):
            raise ValueError('LLFF holdout requires integer filename ranks')
    result, by_content = [], defaultdict(list)
    for frame in frames:
        item = dict(frame)
        rank = item['frame_id']
        if llff_holdout:
            item['sparse_input'] = False
            item['nominal_split'] = ('test' if rank % protocol['test_stride'] == protocol['test_offset']
                                     else 'train')
        else:
            item['sparse_input'] = rank % protocol['sparse_stride'] == 0
            item['nominal_split'] = ('test' if rank % 10 == 5 else
                                     'val' if rank % 10 == protocol['val_mod10'] else 'train')
        if protocol['policy'] == 'content-groups' and item['sparse_input']:
            item['nominal_split'] = 'train'
        item['split'] = item['nominal_split']
        item['content_group_id'] = 'rgb-sha256:' + item['image_pixel_sha256']
        result.append(item)
        by_content[item['image_pixel_sha256']].append(item)
    groups, changed, excluded = [], [], []
    for pixel_sha, members in by_content.items():
        if protocol['policy'] == 'fixed-holdout':
            heldout = [f for f in members if f['nominal_split'] in ('val', 'test')]
            if len({f['nominal_split'] for f in heldout}) > 1:
                raise ValueError('Fixed validation/test frames share content; cannot move heldout IDs')
            if heldout:
                for member in members:
                    if member['nominal_split'] != 'train':
                        continue
                    if member['sparse_input']:
                        raise ValueError('Protected sparse input duplicates heldout; cannot exclude or move frames')
                    member['split'] = 'excluded'
                    member['exclusion_reason'] = 'duplicate_of_heldout'
                    member['duplicate_of_heldout_names'] = sorted(f['name'] for f in heldout)
                    exclusion = {key: member[key] for key in
                                 ('name', 'frame_id', 'exclusion_reason', 'duplicate_of_heldout_names')}
                    excluded.append(exclusion)
                    changed.append({'from': 'train', 'to': 'excluded', **exclusion})
        elif protocol['policy'] == 'content-groups':
            heldout = [f for f in members if f['nominal_split'] != 'train']
            target = ('train' if any(f['sparse_input'] for f in members) else
                      heldout[0]['nominal_split'] if heldout else 'train')
            for member in members:
                member['split'] = target
                if target != member['nominal_split']:
                    changed.append({'name': member['name'], 'frame_id': member['frame_id'],
                                    'from': member['nominal_split'], 'to': target})
        active_splits = sorted({f['split'] for f in members if f['split'] != 'excluded'})
        groups.append({'content_group_id': members[0]['content_group_id'],
                       'image_pixel_sha256': pixel_sha,
                       'image_sha256_values': sorted({f['image_sha256'] for f in members}),
                       'names': [f['name'] for f in members],
                       'frame_ids': [f['frame_id'] for f in members],
                       'split': active_splits[0] if len(active_splits) == 1 else None,
                       'active_splits': active_splits,
                       'excluded_names': [f['name'] for f in members if f['split'] == 'excluded'],
                       'contains_sparse_input': any(f['sparse_input'] for f in members)})
    validate_split_isolation(result)
    if protocol['policy'] in ('fixed-holdout', 'content-groups') and any(f['sparse_input'] and f['split'] != 'train' for f in result):
        raise ValueError('A sparse input was assigned to heldout')
    audit = {'pixel_hash_algorithm': PIXEL_HASH_ALGORITHM,
             'frame_count': len(result), 'unique_content_count': len(groups),
             'duplicate_group_count': sum(len(g['names']) > 1 for g in groups),
             'encoding_variant_group_count': sum(len(g['image_sha256_values']) > 1 for g in groups),
             'nominal_split_counts': dict(Counter(f['nominal_split'] for f in result)),
             'split_counts': {split: sum(f['split'] == split for f in result)
                              for split in ('train', 'val', 'test')},
             'excluded_count': len(excluded), 'excluded_frames': excluded,
             'unique_content_counts_by_split': dict(Counter(g['split'] for g in groups)),
             'cross_split_content_groups': 0, 'reassignments': changed, 'groups': groups}
    return result, audit


def diagnostic_pairs(frames, max_pairs=4, gap=4):
    """Choose fixed rank-spaced TRAIN pairs; never use duplicate-content pairs."""
    train = [f for f in frames if f['split'] == 'train']
    if len(train) < 2:
        return []
    last_start = max(0, len(train) - gap - 1)
    starts = sorted({round(i * last_start / max(1, max_pairs - 1)) for i in range(max_pairs)})
    pairs = []
    for start in starts:
        first = train[start]
        candidates = train[min(start + gap, len(train) - 1):]
        second = next((f for f in candidates if f['image_pixel_sha256'] != first['image_pixel_sha256']), None)
        if second is not None:
            pairs.append((first, second))
    return pairs
