#!/usr/bin/env python3
"""Prepare immutable, full-resolution Part 1 inputs and train-only diagnostics.

Run through p4.ps1 -Action cpu. Source assets are read-only; generated files all
live under the new project's data/part1. No torch/CUDA imports or inference.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '4'

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw

from p1_geometry import (camera_from_record, centered_undistortion,
                         fundamental_from_cameras, sampson_pixels,
                         validate_camera)
from p1_split import (PIXEL_HASH_ALGORITHM, assign_splits, diagnostic_pairs,
                      image_integrity, split_protocol, validate_split_isolation)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/course'
SCENES = {'waymo-405841': ('405841/FRONT', 'rgb', 199),
          'dl3dv-2': ('DL3DV-2', 'rgb', 306),
          're10k-1': ('Re10k-1', 'images', 279)}
OFFICIAL_LOADER = 'https://github.com/3DAgentWorld/S3PO-GS/blob/main/utils/dataset.py'
OFFICIAL_CALIB = 'https://github.com/3DAgentWorld/S3PO-GS/blob/main/configs/mono/waymo/405841.yaml'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_immutable(path, text):
    """An existing committed artifact may be verified, never replaced."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise ValueError(f'Immutable artifact differs; choose a new output directory: {path}')
        return
    # Rename only a new artifact after the complete text was written.
    partial = path.with_name(path.name + '.partial')
    partial.write_text(text, encoding='utf-8')
    partial.replace(path)


def write_immutable_json(path, value):
    write_immutable(path, json.dumps(value, indent=2, allow_nan=False) + '\n')


def require_asset_under(path, root):
    if not Path(path).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f'Asset resolves outside the migrated source/output tree: {path}')


def calibration(path):
    pairs = dict(re.findall(r'\b(fx|fy|cx|cy|k1|k2|k3|p1|p2):\s*([-+0-9.eE]+)', path.read_text()))
    v = {k: float(x) for k, x in pairs.items()}
    K = np.array([[v['fx'], 0, v['cx']], [0, v['fy'], v['cy']], [0, 0, 1.]])
    return K, np.array([v[k] for k in ['k1', 'k2', 'p1', 'p2', 'k3']])


def assert_new_destination(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if str(source).startswith('/data/') and not source.is_relative_to(ROOT.resolve()):
        raise ValueError('Migrate source assets into the new project before preparing data')
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Output must be separate from read-only source')
    # Absolute server input roots are fixed by the project workflow.
    if str(source).startswith('/data/') and not destination.is_relative_to(ROOT.resolve()):
        raise ValueError('Server outputs must remain inside the new project')


def prepare_scene(scene, source_root, output_root, *, split_policy='fixed-holdout',
                  val_mod10=8, sparse_stride=None):
    source_rel, image_dir, expected_count = SCENES[scene]
    src, out = source_root / source_rel, output_root / scene
    assert_new_destination(source_root, out)
    sparse_stride = sparse_stride if sparse_stride is not None else (10 if scene == 'waymo-405841' else 30)
    protocol = split_protocol(split_policy, val_mod10, sparse_stride)
    prior_path, lock_path = out / 'scene.json', out / 'preparation-lock.json'
    require_asset_under(prior_path, out)
    require_asset_under(lock_path, out)
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    if prior and prior.get('split_protocol') != protocol:
        raise ValueError('Existing manifest has a different/legacy split protocol; choose a new output directory')
    if out.exists() and any(out.iterdir()) and not lock_path.exists():
        raise ValueError('Existing output has no matching preparation lock; choose a new output directory')
    files = sorted((src / image_dir).glob('*.png'))  # Non-recursive: excludes notebook backups.
    if len(files) != expected_count:
        raise ValueError(f'{scene}: expected {expected_count} inputs, got {len(files)}')
    for path in files:
        require_asset_under(path, source_root)
    with Image.open(files[0]) as image:
        width, height = image.size
    expected_size = (1920, 1280) if scene == 'waymo-405841' else (256, 256)
    if (width, height) != expected_size:
        raise ValueError(f'{scene}: unexpected input dimensions {(width,height)}')
    metadata_hashes = {}
    if scene == 'waymo-405841':
        import cv2
        cv2.setNumThreads(4)
        calib_files = sorted((src / 'calib').glob('*.txt'))
        if {p.stem for p in calib_files} != {p.stem for p in files}:
            raise ValueError('Waymo calibration/image mismatch')
        for path in calib_files:
            require_asset_under(path, source_root)
        K_raw, D = calibration(calib_files[0])
        for path in calib_files:
            other_K, other_D = calibration(path)
            if not (np.array_equal(K_raw, other_K) and np.array_equal(D, other_D)):
                raise ValueError('Unexpected time-varying Waymo calibration')
            metadata_hashes[str(path)] = digest(path)
        K, mx, my = centered_undistortion(K_raw, D, (width, height))
        poses, old = [], []
        for path in files:
            pose_file, old_file = src / 'gt' / f'{path.stem}.txt', src / 'gt_old' / f'{path.stem}.txt'
            require_asset_under(pose_file, source_root)
            require_asset_under(old_file, source_root)
            poses.append(np.loadtxt(pose_file))
            old.append(np.loadtxt(old_file))
            metadata_hashes[str(pose_file)] = digest(pose_file)
            metadata_hashes[str(old_file)] = digest(old_file)
        offsets = np.asarray(old)[:, :3, 3] - np.asarray(poses)[:, :3, 3]
        if not np.allclose(np.asarray(old)[:, :3, :3], np.asarray(poses)[:, :3, :3], atol=1e-10):
            raise ValueError('Waymo gt and gt_old rotations differ')
        if not np.allclose(offsets, offsets[0], atol=1e-8):
            raise ValueError('Waymo gt and gt_old are not a constant world translation apart')
        preprocessing = {'operation': 'calibrated_undistortion', 'input_size': [width,height],
            'output_size': [width,height], 'K_input': K_raw.tolist(), 'distortion_k1_k2_p1_p2_k3': D.tolist(),
            'K_output': K.tolist(), 'interpolation': 'cv2.INTER_LINEAR',
            'valid_pixel_fraction': 1.0, 'principal_point': 'width/2,height/2',
            'policy': 'alpha0 centered field-of-view; focal length adjusted to retain bilinear support at every output pixel',
            'source_distortion_evidence': OFFICIAL_CALIB,
            'source_distortion_caveat': 'Course calibration and resolution exactly match the official distorted=True dataset configuration; no independent calibration capture was supplied.'}
        provenance = {'kind': 'course_provided_reference', 'source': str(src / 'gt'),
            'convention': 'OpenCV camera-to-world 4x4', 'convention_evidence': OFFICIAL_LOADER,
            'metric_units': 'Waymo provenance suggests meters; treated as supplied reference units',
            'gt_old_constant_world_translation': offsets[0].tolist(),
            'measurement_provenance': 'No independent sensor-accuracy documentation accompanies the course copy.'}
        records = None
    else:
        metadata_path = src / 'cameras.json'
        require_asset_under(metadata_path, source_root)
        require_asset_under(src / 'intrinsics.json', source_root)
        record_list = json.loads(metadata_path.read_text())
        records = {r['image_name']: r for r in record_list}
        if len(records) != len(files) or set(records) != {p.name for p in files}:
            raise ValueError('Image/reference-camera names do not match exactly')
        K, _ = camera_from_record(records[files[0].name], width, height)
        poses = []
        for path in files:
            this_K, c2w = camera_from_record(records[path.name], width, height)
            if not np.allclose(K, this_K, atol=1e-9):
                raise ValueError('Unexpected varying normalized intrinsics')
            poses.append(c2w)
        metadata_hashes[str(metadata_path)] = digest(metadata_path)
        metadata_hashes[str(src / 'intrinsics.json')] = digest(src / 'intrinsics.json')
        preprocessing = {'operation': 'byte_preserving_copy', 'input_size': [width,height],
                         'output_size': [width,height], 'K_output': K.tolist(),
                         'policy': 'Course normalized pinhole calibration; no additional warp or image enhancement.'}
        provenance = {'kind': 'course_provided_reference', 'source': str(metadata_path),
            'convention': 'OpenCV camera-to-world; cam_quat is xyzw; normalized intrinsics multiplied by width/height',
            'convention_evidence': OFFICIAL_LOADER,
            'metric_units': 'unspecified reference units; do not label as meters',
            'measurement_provenance': 'Course-provided reference cameras, not independently authenticated sensor ground truth.'}
    if prior and (prior['preprocessing'] != preprocessing or prior['source_metadata_sha256'] != metadata_hashes):
        raise ValueError('Existing prepared dataset differs from current metadata/preprocessing; choose a new output directory')
    lock = {'schema_version': 2, 'scene': scene, 'source_root': str(src.resolve()),
            'split_protocol': protocol, 'preprocessing': preprocessing,
            'source_metadata_sha256': metadata_hashes}
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('Prepared/partial output has different source, preprocessing or split policy; use a new directory')
    out.mkdir(parents=True, exist_ok=True)
    write_immutable_json(lock_path, lock)
    for directory in (out / 'images', out / 'train' / 'images', out / 'diagnostics'):
        require_asset_under(directory, out)
    (out / 'images').mkdir(exist_ok=True)
    (out / 'train' / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'diagnostics').mkdir(exist_ok=True)
    previous_frames = {f['name']: f for f in prior['frames']} if prior else {}
    frames = []
    for i, (path, c2w) in enumerate(zip(files, poses)):
        validate_camera(K, c2w)
        with Image.open(path) as image:
            if image.size != (width, height) or image.mode != 'RGB':
                raise ValueError(f'Unexpected dimensions or channels: {path}')
        source_hashes = image_integrity(path)
        source_sha = source_hashes['image_sha256']
        dst = out / 'images' / path.name
        require_asset_under(dst, out)
        old_frame = previous_frames.get(path.name)
        if old_frame and (old_frame['source_sha256'] != source_sha or not dst.exists() or digest(dst) != old_frame['image_sha256']):
            raise ValueError(f'Existing prepared data/source changed: {path.name}')
        if not dst.exists():
            if scene == 'waymo-405841':
                source_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                rectified = cv2.remap(source_image, mx, my, cv2.INTER_LINEAR)
                if not cv2.imwrite(str(dst), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                    raise OSError(f'Cannot write {dst}')
            else:
                shutil.copyfile(path, dst)
        elif not old_frame:
            # A connection loss may leave complete images before scene.json was
            # committed. Recompute their expected bytes rather than trusting them.
            if scene == 'waymo-405841':
                source_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                rectified = cv2.remap(source_image, mx, my, cv2.INTER_LINEAR)
                ok, encoded = cv2.imencode('.png', rectified, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if not ok:
                    raise OSError(f'Cannot encode expected image {path}')
                expected_sha = hashlib.sha256(encoded.tobytes()).hexdigest()
            else:
                expected_sha = source_sha
            if digest(dst) != expected_sha:
                raise ValueError(f'Untracked image does not match current preprocessing: {dst}')
        prepared_hashes = image_integrity(dst)
        if (prepared_hashes['width'], prepared_hashes['height']) != (width, height):
            raise ValueError(f'Prepared image dimensions changed: {dst}')
        if scene != 'waymo-405841' and prepared_hashes != source_hashes:
            raise ValueError(f'Byte/pixel preserving copy verification failed: {dst}')
        if old_frame and (old_frame.get('image_pixel_sha256') != prepared_hashes['image_pixel_sha256'] or
                          old_frame.get('source_pixel_sha256') != source_hashes['image_pixel_sha256']):
            raise ValueError(f'Existing source/prepared decoded RGB changed: {path.name}')
        frame = {'frame_id': i, 'name': path.name,
                 'image_path': str(dst.resolve()), 'source_path': str(path.resolve()),
                 'source_sha256': source_sha, 'image_sha256': prepared_hashes['image_sha256'],
                 'source_pixel_sha256': source_hashes['image_pixel_sha256'],
                 'image_pixel_sha256': prepared_hashes['image_pixel_sha256'],
                 'width': width, 'height': height, 'K': K.tolist(), 'K_ref': K.tolist(),
                 'c2w': c2w.tolist(), 'c2w_ref': c2w.tolist()}
        if records and 'timestamp' in records[path.name]:
            frame['source_timestamp'] = records[path.name]['timestamp']
        frames.append(frame)
        if (i + 1) % 50 == 0:
            print(f'{scene}: prepared {i+1}/{len(files)}', flush=True)
    frames, group_audit = assign_splits(frames, protocol)
    validate_split_isolation(frames)
    if prior is not None and prior['frames'] != frames:
        raise ValueError('Existing manifest frames or partition changed; choose a new output directory')
    splits = {s: [f['name'] for f in frames if f['split'] == s] for s in ['train','val','test']}
    train_dir = out / 'train' / 'images'
    if set(p.name for p in train_dir.iterdir()) - set(splits['train']):
        raise ValueError('Training directory contains files outside the frozen train partition')
    # Partition decisions are complete before any frontend-visible links exist.
    for frame in frames:
        if frame['split'] != 'train':
            continue
        dst = Path(frame['image_path'])
        link = train_dir / frame['name']
        if link.exists() or link.is_symlink():
            if link.is_symlink() and link.resolve() != dst:
                raise ValueError(f'Unexpected training image link {link}')
            if not link.is_symlink() and image_integrity(link) != image_integrity(dst):
                raise ValueError(f'Unexpected training image copy {link}')
        else:
            try:
                link.symlink_to(dst)
            except OSError:
                if os.name != 'nt':
                    raise
                # Windows fixtures/users may lack symlink privileges.
                shutil.copyfile(dst, link)
                if image_integrity(link) != image_integrity(dst):
                    raise ValueError(f'Training copy verification failed: {link}')
    if set(p.name for p in (out / 'train' / 'images').iterdir()) != set(splits['train']):
        raise ValueError('Training directory contains extra/missing files')
    prepared = {'schema_version': 2, 'scene': scene, 'width': width, 'height': height,
        'K_ref': K.tolist(), 'coordinate_system': 'OpenCV: x right, y down, z forward; c2w',
        'pixel_coordinate_convention': 'opencv_integer_centers',
        'reference_provenance': provenance, 'source_root': str(src.resolve()),
        'source_metadata_sha256': metadata_hashes, 'preprocessing': preprocessing,
        'split_rule': protocol['group_rule'], 'split_protocol': protocol,
        'pixel_hash_algorithm': PIXEL_HASH_ALGORITHM,
        'content_group_audit': group_audit,
        'split_counts': {k: len(v) for k,v in splits.items()},
        'excluded_count': group_audit['excluded_count'],
        'excluded_frame_policy': 'Excluded frames remain audited in frames/images; never used by initialization, training or evaluation.',
        'usage_policy': 'Only train frames may enter initialization, matching, BA, point clouds or GS optimization. Reference K/c2w are for evaluation except shared calibrated undistortion.',
        'frames': frames}
    # Compare a resumed manifest before committing or rewriting any split artifacts.
    if prior is not None and prior != prepared:
        raise ValueError('Existing manifest differs; choose a new output directory')
    write_immutable_json(prior_path, prepared)
    write_immutable_json(out / 'splits.json', splits)
    write_immutable_json(out / 'content-groups.json', group_audit)
    write_immutable_json(out / 'excluded.json', group_audit['excluded_frames'])
    write_immutable(out / 'excluded.txt', ''.join(f['name'] + '\n' for f in frames if f['split'] == 'excluded'))
    for split, names in splits.items():
        write_immutable(out / f'{split}.txt', '\n'.join(names) + '\n')
    diagnostic = diagnose(prepared, out / 'diagnostics')
    write_json(out / 'diagnostics' / 'geometry.json', diagnostic)
    print(json.dumps({'scene': scene, 'manifest': str(prior_path), 'sha256': digest(prior_path),
                      'split_counts': prepared['split_counts'], 'excluded_count': prepared['excluded_count'],
                      'warnings': diagnostic['warnings']}), flush=True)
    return {'scene': scene, 'scene_json': str(prior_path.resolve()), 'sha256': digest(prior_path),
            'split_counts': prepared['split_counts'], 'excluded_count': prepared['excluded_count']}


def diagnose(scene, out):
    """Inspect reference geometry with TRAIN images only; never adapt to test RGB."""
    import cv2
    cv2.setNumThreads(4)
    frames = scene['frames']; results = []; warnings = []
    cv2.setRNGSeed(42)
    sift = cv2.SIFT_create(nfeatures=2500)
    for pair in diagnostic_pairs(frames):
        i, j = [f['frame_id'] for f in pair]
        assert all(f['split'] == 'train' for f in pair)
        images = [cv2.imread(f['image_path'], cv2.IMREAD_GRAYSCALE) for f in pair]
        scale = min(1., 960 / images[0].shape[1])
        if scale < 1:
            images = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for im in images]
        Ks = [np.diag([scale,scale,1.]) @ np.asarray(f['K']) for f in pair]
        kd = [sift.detectAndCompute(im, None) for im in images]
        if any(d is None for _, d in kd):
            warnings.append(f'No SIFT descriptors in diagnostic pair {i}-{j}')
            continue
        matches = cv2.BFMatcher().knnMatch(kd[0][1], kd[1][1], k=2)
        matches = [m[0] for m in matches if len(m)==2 and m[0].distance < .75*m[1].distance]
        if len(matches) < 8:
            warnings.append(f'Insufficient diagnostic matches {i}-{j}')
            continue
        p = np.array([kd[0][0][m.queryIdx].pt for m in matches])
        q = np.array([kd[1][0][m.trainIdx].pt for m in matches])
        _, mask = cv2.findFundamentalMat(p, q, cv2.USAC_MAGSAC, 1.5, .999)
        if mask is None:
            warnings.append(f'Image-only F estimation failed {i}-{j}')
            continue
        p, q = p[mask.ravel()>0], q[mask.ravel()>0]
        if len(p) < 8:
            warnings.append(f'Insufficient geometric matches in diagnostic pair {i}-{j}')
            continue
        hypotheses = {}
        for mode in ['c2w_opencv','w2c_opencv','c2w_opengl','w2c_opengl']:
            poses = [np.asarray(f['c2w']) for f in pair]
            if mode.startswith('w2c'):
                poses = [np.linalg.inv(pose) for pose in poses]
            if mode.endswith('opengl'):
                poses = [pose @ np.diag([1,-1,-1,1]) for pose in poses]
            F = fundamental_from_cameras(Ks[0], poses[0], Ks[1], poses[1])
            errors = sampson_pixels(p, q, F)
            hypotheses[mode] = {'median_sampson_px': float(np.median(errors)),
                               'fraction_below_2px': float(np.mean(errors < 2))}
        results.append({'frame_ids': [i,j], 'image_scale': scale, 'matches_after_data_only_ransac': len(p),
                        'conventions': hypotheses})
        if hypotheses['c2w_opencv']['median_sampson_px'] > 2:
            warnings.append(f'Reference/image inconsistency in training pair {i}-{j}; no reference correction applied')
    # Six training-only representative views: full scene coverage and split isolation.
    train = [f for f in frames if f['split']=='train']
    selected = [train[int(i)] for i in np.linspace(0,len(train)-1,6)]
    sheet = Image.new('RGB', (960, 2*260), 'white'); draw = ImageDraw.Draw(sheet)
    for n, frame in enumerate(selected):
        with Image.open(frame['image_path']) as im:
            im.thumbnail((320,230)); x,y=(n%3)*320,(n//3)*260
            sheet.paste(im, (x,y)); draw.text((x+4,y+234), f"{frame['name']} / train", fill='black')
    sheet.save(out / 'train_contact_sheet.jpg', quality=92)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    positions = np.array([f['c2w'] for f in frames])[:,:3,3]
    fig=plt.figure(figsize=(8,6)); ax=fig.add_subplot(projection='3d')
    for split,color in [('train','tab:blue'),('val','tab:orange'),('test','tab:red')]:
        ids=[i for i,f in enumerate(frames) if f['split']==split]
        ax.scatter(*positions[ids].T, s=9, c=color, label=split)
    ax.set(xlabel='Reference X',ylabel='Reference Y',zlabel='Reference Z',title=scene['scene'])
    ax.legend(); fig.tight_layout(); fig.savefig(out/'reference_trajectory.png',dpi=150); plt.close(fig)
    return {'computed_at_utc': datetime.now(timezone.utc).isoformat(),
            'purpose': 'Reference convention/quality diagnostic only; does not feed initialization or train geometry',
            'pair_selection': 'four uniformly spaced starts in frozen train list; second four train ranks later, skipping identical RGB',
            'diagnostic_max_width': 960,
            'selected_convention': 'c2w_opencv; supported by official dataset loader and aggregate epipolar checks',
            'pairs': results, 'warnings': warnings}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=SOURCE)
    parser.add_argument('--output-root', type=Path, default=ROOT/'data'/'part1')
    parser.add_argument('--scene', choices=['all',*SCENES], default='all')
    parser.add_argument('--split-policy', choices=['fixed-holdout','content-groups','legacy'], default='fixed-holdout',
                        help='Keep uniform heldout IDs fixed; exclude their train duplicates. Other policies require explicit selection.')
    parser.add_argument('--val-mod10', type=int, choices=[0,1,2,3,4,6,7,8,9], default=8,
                        help='Fixed validation original-rank residue; repaired Re10k retains 8.')
    parser.add_argument('--sparse-stride', type=int, default=None,
                        help='Protected original-rank sparse stride; default Waymo=10, DL3DV/Re10k=30.')
    args=parser.parse_args()
    selected=SCENES if args.scene=='all' else [args.scene]
    summaries=[prepare_scene(scene,args.source_root,args.output_root, split_policy=args.split_policy,
                             val_mod10=args.val_mod10, sparse_stride=args.sparse_stride) for scene in selected]
    write_immutable_json(args.output_root/'prepared-scenes.json', summaries)


if __name__=='__main__':
    main()
