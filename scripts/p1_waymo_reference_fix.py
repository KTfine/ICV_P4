#!/usr/bin/env python3
"""Create a NEW Waymo reference-only manifest using fixed calibration composition.

No fitting, model-camera access, image processing, reconstruction, or GPU use.
Original manifests, calibration files and RGB files are never written.
"""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '4'

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Q = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
CONDITION = ('course pose interpreted as vehicle-origin pose in OpenCV-aligned axes; '
             'metadata composition supported by train-only diagnostics, source export script unavailable')
SOURCES = [
    {'url': 'https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto',
     'scope': 'Official camera calibration extrinsic is camera-frame to vehicle-frame. This does not authenticate the course Tr_velo_to_cam exporter.'},
    {'url': 'https://github.com/3DAgentWorld/S3PO-GS/blob/main/utils/dataset.py',
     'scope': 'WaymoParser consumes course gt matrices as camera-to-world; source pose export/composition is not implemented there.'},
]


def checked_path(root, path):
    path = Path(path)
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes the new project: {path}')
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                   ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def validate_transform(matrix, label):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'{label}: expected a finite 4x4 transform')
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-12, rtol=0):
        raise ValueError(f'{label}: invalid homogeneous row')
    R = matrix[:3, :3]
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-5, rtol=0)):
        raise ValueError(f'{label}: rotation is not proper')
    return matrix


def parse_extrinsic(text):
    matches = re.findall(r'^\s*Tr_velo_to_cam\s*:\s*([^\r\n]+)', text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError('Expected exactly one Tr_velo_to_cam field')
    values = np.asarray([float(value) for value in matches[0].split()], dtype=float)
    if values.shape != (12,):
        raise ValueError('Tr_velo_to_cam must contain 12 numbers')
    matrix = np.eye(4)
    matrix[:3] = values.reshape(3, 4)
    return validate_transform(matrix, 'Tr_velo_to_cam')


def fixed_delta(extrinsic):
    extrinsic = validate_transform(extrinsic, 'Tr_velo_to_cam')
    Q4 = np.eye(4); Q4[:3, :3] = Q
    delta = Q4 @ np.linalg.inv(extrinsic) @ np.linalg.inv(Q4)
    return validate_transform(delta, 'fixed camera extrinsic composition')


def read_calibrations(root, directory, names):
    directory = checked_path(root, directory)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate frame names')
    expected = {Path(name).stem + '.txt' for name in names}
    actual = {path.name for path in directory.glob('*.txt')}
    if actual != expected:
        raise ValueError('Calibration/frame filenames do not match exactly')
    shared, records = None, []
    for name in names:
        path = checked_path(root, directory / (Path(name).stem + '.txt'))
        content = path.read_bytes()
        matrix = parse_extrinsic(content.decode('utf-8-sig'))
        if shared is None:
            shared = matrix
        elif not np.array_equal(matrix, shared):
            raise ValueError(f'Calibration extrinsic changes across frames: {name}')
        records.append({'frame_name': name, 'path': str(path.relative_to(root)),
                        'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)})
    if shared is None:
        raise ValueError('No calibration frames')
    return shared, records


def apply_reference_transform(manifest, delta):
    """Pure transformation; all non-pose frame fields remain exactly equal."""
    if 'reference_fix' in manifest:
        raise ValueError('Refusing to compose the correction a second time')
    delta = validate_transform(delta, 'delta')
    result, backup = copy.deepcopy(manifest), []
    for original, corrected in zip(manifest['frames'], result['frames']):
        pose = validate_transform(original['c2w_ref'], original['name'])
        alias = validate_transform(original['c2w'], original['name'] + ':c2w')
        if not np.array_equal(pose, alias):
            raise ValueError(f'c2w/c2w_ref mismatch before correction: {original["name"]}')
        transformed = validate_transform(pose @ delta, original['name'] + ':corrected')
        corrected['c2w_ref'] = transformed.tolist()
        corrected['c2w'] = transformed.tolist()
        backup.append({key: copy.deepcopy(original[key]) for key in ('frame_id', 'name', 'c2w', 'c2w_ref')})
    original_nonpose = [{key: value for key, value in f.items() if key not in ('c2w', 'c2w_ref')} for f in manifest['frames']]
    corrected_nonpose = [{key: value for key, value in f.items() if key not in ('c2w', 'c2w_ref')} for f in result['frames']]
    if original_nonpose != corrected_nonpose:
        raise RuntimeError('A non-reference frame field changed')
    return result, backup, {'all_non_pose_frame_fields_exactly_equal': True,
        'non_pose_frame_fields_sha256_before': canonical_hash(original_nonpose),
        'non_pose_frame_fields_sha256_after': canonical_hash(corrected_nonpose)}


def generate(root, source_manifest, calibration_directory, output_root):
    root = Path(root).resolve()
    source_manifest = checked_path(root, source_manifest)
    calibration_directory = checked_path(root, calibration_directory)
    output_root = checked_path(root, output_root)
    if output_root.exists():
        raise FileExistsError('Output root exists; never overwrite or resume this correction')
    if source_manifest.is_relative_to(output_root) or calibration_directory.is_relative_to(output_root):
        raise ValueError('Output must be separate from all inputs')
    source_bytes = source_manifest.read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    manifest = json.loads(source_bytes)
    frames = manifest['frames']
    if manifest.get('scene') != 'waymo-405841' or len(frames) != 199:
        raise ValueError('Expected the complete 199-frame Waymo-405841 manifest')
    if [f['frame_id'] for f in frames] != list(range(199)):
        raise ValueError('Original chronological ranks must remain 0..198')
    if [f['name'] for f in frames] != [f'{rank:06d}.png' for rank in range(199)]:
        raise ValueError('Unexpected original frame filenames')
    for frame in frames:
        for key in ('image_path', 'source_path'):
            path = checked_path(root, frame[key])
            if not path.is_file():
                raise FileNotFoundError(path)
    extrinsic, calibration_records = read_calibrations(root, calibration_directory, [f['name'] for f in frames])
    delta = fixed_delta(extrinsic)
    corrected, poses, identity = apply_reference_transform(manifest, delta)
    scene_output = output_root / manifest['scene']
    corrected['reference_fix'] = {
        'kind': 'fixed_metadata_extrinsic_composition',
        'source_manifest': str(source_manifest.relative_to(root)), 'source_manifest_sha256': source_sha,
        'sidecar': str((scene_output/'reference-fix.json').relative_to(root)),
        'original_pose_sidecar': str((scene_output/'reference-poses-before.json').relative_to(root)),
        'formula': 'T_corrected = T_course @ Q4 @ inv(Tr_velo_to_cam4) @ inv(Q4)',
        'conditional_semantics': CONDITION, 'fitted_parameters': False,
    }
    corrected['reference_provenance'] = {**copy.deepcopy(manifest.get('reference_provenance', {})),
        'kind': 'course_reference_with_fixed_metadata_extrinsic_composition',
        'reference_fix': corrected['reference_fix'],
        'authoritative_context_sources': SOURCES,
        'measurement_provenance': 'Conditional metadata correction; course source export script and independent sensor-accuracy evidence remain unavailable.'}
    splits = {split: [f['name'] for f in frames if f['split'] == split] for split in ('train', 'val', 'test')}
    if manifest['split_counts'] != {key: len(value) for key, value in splits.items()}:
        raise ValueError('Source split counts are inconsistent')
    group_audit = manifest['content_group_audit']
    excluded = group_audit['excluded_frames']
    if manifest['excluded_count'] != sum(f['split'] == 'excluded' for f in frames):
        raise ValueError('Source excluded count is inconsistent')
    sidecars = {'splits.json': splits, 'content-groups.json': group_audit, 'excluded.json': excluded}
    source_sidecars = {}
    for name, expected in sidecars.items():
        existing = checked_path(root, source_manifest.parent/name)
        if existing.exists():
            data = existing.read_bytes()
            if json.loads(data) != expected:
                raise ValueError(f'Source {name} disagrees with manifest')
            source_sidecars[str(existing.relative_to(root))] = hashlib.sha256(data).hexdigest()
    ignored_top = {'frames', 'reference_fix', 'reference_provenance'}
    original_top = {k: v for k, v in manifest.items() if k not in ignored_top}
    corrected_top = {k: v for k, v in corrected.items() if k not in ignored_top}
    if original_top != corrected_top:
        raise RuntimeError('Non-reference top-level metadata changed')
    identity.update({'frame_count_before': len(frames), 'frame_count_after': len(corrected['frames']),
        'original_ranks_and_order_preserved': True, 'frame_names_preserved': True,
        'all_RGB_paths_hashes_sizes_preserved': True, 'all_K_and_K_ref_preserved': True,
        'all_split_assignments_and_counts_preserved': True, 'preprocessing_exactly_preserved': True,
        'non_reference_top_level_fields_exactly_equal': True,
        'non_reference_top_level_sha256': canonical_hash(original_top),
        'split_counts': manifest['split_counts'], 'excluded_count': manifest['excluded_count'],
        'RGB_files_copied_or_processed': False, 'RGB_bytes_rehashed_in_this_step': False,
        'RGB_integrity_basis': 'Preserve existing source manifest hashes and image paths exactly; this step only transforms reference matrices.',
        'calibration_count': len(calibration_records), 'calibration_extrinsics_exactly_equal': True,
        'all_transforms_have_proper_rotation': True,
        'initializer_cameras_or_quality_scores_used': False, 'new_geometry_diagnostics_generated': False})
    new_manifest_bytes = json_bytes(corrected)
    report = {'schema_version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scene': manifest['scene'], 'cpu_threads': 4, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'inputs': {'source_manifest': str(source_manifest.relative_to(root)), 'source_manifest_sha256': source_sha,
                   'source_sidecars_sha256': source_sidecars, 'calibrations': calibration_records,
                   'script_sha256': file_hash(Path(__file__))},
        'outputs': {'manifest': str((scene_output/'scene.json').relative_to(root)),
                    'manifest_sha256': hashlib.sha256(new_manifest_bytes).hexdigest()},
        'transformation': {'Q_raw_to_OpenCV': Q.tolist(), 'Tr_velo_to_cam4': extrinsic.tolist(),
            'Delta': delta.tolist(), 'formula': 'Delta=Q4@inv(Tr4)@inv(Q4); T_new=T_source@Delta',
            'composition_side': 'right; camera/local coordinates', 'fits_or_parameter_search': False,
            'both_rotation_and_translation_composed': True,
            'world_recentering': 'Retain original world translation gauge; do not recenter corrected first camera'},
        'conditional_semantics': CONDITION, 'authoritative_context_sources': SOURCES,
        'source_reference_provenance': manifest.get('reference_provenance'),
        'identity_verification': identity,
        'limitations': ['Calibration field semantics are interpreted conditionally; official Waymo extrinsic conventions alone do not establish the course exporter implementation.',
            'This corrects a declared reference-frame composition; it does not calibrate timestamps or rolling shutter.',
            'No old reference geometry diagnostic is copied as evidence for the corrected references.']}
    # Validate immutable inputs again before creating any output directory.
    if file_hash(source_manifest) != source_sha:
        raise RuntimeError('Source manifest changed during correction')
    for record in calibration_records:
        if file_hash(checked_path(root, record['path'])) != record['sha256']:
            raise RuntimeError('Calibration changed during correction')
    for name, expected_hash in source_sidecars.items():
        if file_hash(checked_path(root, name)) != expected_hash:
            raise RuntimeError('Source sidecar changed during correction')
    output_root.mkdir(parents=True, exist_ok=False)
    scene_output.mkdir()
    payloads = {'scene.json': new_manifest_bytes, 'reference-fix.json': json_bytes(report),
                'reference-poses-before.json': json_bytes({'source_manifest_sha256': source_sha, 'frames': poses})}
    payloads.update({name: json_bytes(data) for name, data in sidecars.items()})
    payloads.update({f'{split}.txt': ('\n'.join(names)+'\n').encode('utf-8') for split, names in splits.items()})
    payloads['excluded.txt'] = ''.join(f['name']+'\n' for f in frames if f['split']=='excluded').encode('utf-8')
    for name, data in payloads.items():
        with (scene_output/name).open('xb') as stream:
            stream.write(data)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, default=Path('data/part1-waymo-v2/waymo-405841/scene.json'))
    parser.add_argument('--calib-source', type=Path, default=Path('data/course/405841/FRONT/calib'))
    parser.add_argument('--output-root', type=Path, default=Path('data/part1-waymo-v3'))
    args = parser.parse_args()
    report = generate(ROOT, args.source_manifest, args.calib_source, args.output_root)
    print(json.dumps({'manifest': report['outputs']['manifest'], 'manifest_sha256': report['outputs']['manifest_sha256'],
                      'reference_only': True, 'frames': report['identity_verification']['frame_count_after'],
                      'split_counts': report['identity_verification']['split_counts']}))


if __name__ == '__main__':
    main()
