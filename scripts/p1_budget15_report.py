#!/usr/bin/env python3
"""Audit and publish the fixed-15k Part 1 comparison from completed outputs.

CPU only. Never trains, renders a model, downloads data, or selects by test
quality. Charts use recorded float metrics; image plates use existing PNGs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import textwrap

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'

import numpy as np

METHODS = ('colmap', 'vggt', 'omega', 'da3')
SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841')
STEPS = (1000, 3000, 5000, 7000, 9000, 11000, 13000, 15000)
LABELS = {'colmap': 'COLMAP', 'vggt': 'VGGT', 'omega': 'VGGT-Omega', 'da3': 'DA3',
          'reference_k': 'VGGT + reference K'}
SCENE_LABELS = {'re10k-1': 'Re10k-1', 'dl3dv-2': 'DL3DV-2', 'waymo-405841': 'Waymo',
                'mip360-counter': 'Counter', 'mip360-stump': 'Stump'}
COLORS = {'colmap': '#2474A6', 'vggt': '#D26936', 'omega': '#27846C', 'da3': '#8760A6',
          'reference_k': '#27846C'}
METRICS = ('psnr', 'ssim', 'lpips_vgg')
# These audited sources measure the VGGT input-plan audit before constructing
# its model and do not put it inside any InitTimer exclusion. Both newline
# encodings are accepted for both the frozen server and portable public adapter.
# The public variant changes checkpoint lookup; the timed network/input-plan
# functions are AST-identical to the server variant.
INPUT_PLAN_AUDITED_SOURCES = {
    'p1_initialize.py': {
        '142aeec106c37d514500b4d9cfbba893dbdb9cc155d4fdee9a6dfa6f7ea5d297',
        '29d558b9cc24590d5f6d7a00e71b91c252899a7ad6666c15c22f604edf919983',
        '48076a0ebb20c02643d039c9362ca43b65886d83ae2ffa0128767dbb065f7470',
        'e1d20cebca2eda307224fddd44e5a0db7de9182cf3f522b9105ea4b9ec8f6da5'},
    'p1_runtime_initialize.py': {
        'dd0a85603da1021d5733a46a98460f77c846690243bb313c423d6b62252acc88',
        'f30eebf4570340b2e56adc020773f106f85a6f374bb494c6a0d19f8bd6de376f'},
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def within(root, path):
    path = Path(path)
    result = (path if path.is_absolute() else root / path).resolve()
    if root.resolve() not in result.parents:
        raise ValueError('Source escaped current project: ' + str(path))
    return result


def close(actual, expected, label):
    if not math.isfinite(actual) or not math.isfinite(expected) or not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-7):
        raise ValueError(f'{label}: {actual} != {expected}')


def nonnegative(record, name):
    value = record.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('Invalid recorded time: ' + name)
    return float(value)


def accounting(record, wall, fields, residual):
    terms = [nonnegative(record, field) for field in fields]
    close(nonnegative(record, wall), sum(terms), 'Runtime components')
    close(record[residual], 0.0, 'Runtime residual')


def clean_initialization_time(runtime, status, method, train_names):
    """Subtract only one explicitly measured, disjoint CPU diagnostic phase.

    With the frozen VGGT defaults, input planning retains all images in their
    original order. Its duplicate-pixel audit is not needed to produce those
    inputs. Model loading and actual network image preprocessing remain timed.
    The immutable source records retain the original runtime and phase timer.
    """
    raw = nonnegative(runtime, 'init_seconds')
    excluded = nonnegative(runtime, 'excluded_diagnostic_seconds')
    phase = 0.0
    if method == 'vggt':
        hashes = runtime.get('script_sha256', {})
        if any(hashes.get(name) not in allowed for name, allowed in INPUT_PLAN_AUDITED_SOURCES.items()):
            raise ValueError('VGGT input-plan correction requires the audited initializer sources')
        config = status['config']; plan = status['vggt_inference']
        count = len(train_names); identity = list(range(count))
        if (not count or config.get('vggt_reference') != 'first'
                or config.get('vggt_deduplicate_exact_rgb') is not False
                or plan.get('reference_policy') != 'first' or plan.get('reference_original_index') != 0
                or plan.get('reference_name') != train_names[0] or plan.get('deduplication') != 'disabled'
                or plan.get('num_original_training_frames') != count or plan.get('num_inference_images') != count
                or plan.get('inference_input_names') != train_names or status.get('input_names') != train_names
                or plan.get('inference_to_original_index') != identity or plan.get('original_to_inference_index') != identity):
            raise ValueError('VGGT input-plan correction requires unchanged default inputs and identity order')
        breakdown = runtime['excluded_breakdown_seconds']
        expected = {'adapter_metadata_io', 'export_equivalence_audit', 'structural_validation'}
        if set(breakdown) != expected:
            raise ValueError('Unknown/already excluded input-plan timing; refusing possible double subtraction')
        close(sum(nonnegative(breakdown, key) for key in breakdown), excluded, 'Recorded initializer exclusions')
        phase = nonnegative(status['timing_seconds'], 'inference_input_plan')
        if phase >= raw:
            raise ValueError('VGGT input-plan duration is not a proper part of the initialization interval')
    clean = raw - phase
    close(nonnegative(runtime, 'initialization_wall_seconds'), clean + excluded + phase,
          'Corrected initialization accounting')
    return {'initialization_seconds': clean, 'initialization_raw_seconds': raw,
            'initialization_input_plan_excluded_seconds': phase,
            'initialization_excluded_diagnostics_seconds': excluded + phase}


def checked_metrics(path, manifest, method, iteration, split='test'):
    metrics = read(path)
    names = [f['name'] for f in manifest['frames'] if f['split'] == split]
    if (metrics['scene'] != manifest['scene'] or metrics['method'] != method or metrics['split'] != split
            or metrics['iteration'] != iteration or metrics['view_count'] != len(names)
            or [v['name'] for v in metrics['per_view']] != names or not names):
        raise ValueError('Evaluation identity/coverage mismatch: ' + str(path))
    for key in METRICS:
        close(metrics[key], float(np.mean([v[key] for v in metrics['per_view']])), 'Evaluation mean ' + key)
    return metrics


def camera_errors(cameras, frames, alignment):
    train = [f for f in frames if f['split'] == 'train']
    names = [f['name'] for f in train]
    if [c['name'] for c in cameras] != names or alignment['fit_names'] != names:
        raise ValueError('Camera alignment must use all training cameras in order')
    pred = np.asarray([c['c2w'] for c in cameras], dtype=float)
    ref = np.asarray([f.get('c2w_ref', f.get('c2w')) for f in train], dtype=float)
    rotation, translation = np.asarray(alignment['rotation']), np.asarray(alignment['translation'])
    centers = alignment['scale'] * (pred[:, :3, 3] @ rotation.T) + translation
    radius = np.sqrt(np.mean(np.sum((ref[:, :3, 3] - ref[:, :3, 3].mean(0)) ** 2, axis=1)))
    if radius <= 1e-10:
        raise ValueError('Degenerate reference trajectory')
    distance = np.linalg.norm(centers - ref[:, :3, 3], axis=1)
    residual = np.transpose(ref[:, :3, :3], (0, 2, 1)) @ (rotation[None] @ pred[:, :3, :3])
    angles = np.degrees(np.arccos(np.clip((np.trace(residual, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    focal = np.asarray([[c['K'][0][0] / c['width'], c['K'][1][1] / c['height']] for c in cameras])
    focal_ref = np.asarray([[f.get('K_ref', f.get('K'))[0][0] / f['width'],
                             f.get('K_ref', f.get('K'))[1][1] / f['height']] for f in train])
    result = {'nate_percent': float(100 * np.sqrt(np.mean(distance ** 2)) / radius),
              'rotation_mean_deg': float(angles.mean()),
              'focal_mean_absolute_relative_error_percent': float(100 * np.abs(focal / focal_ref - 1).mean())}
    close(result['nate_percent'], 100 * alignment['ate_rmse_over_reference_rms_radius'], 'Aligned camera centers')
    close(result['rotation_mean_deg'], alignment['rotation_mean_deg'], 'Aligned camera rotations')
    return result


def verify_protocol(root, manifest_path, initialization, model, *, expected_iterations, baseline=None):
    manifest, protocol = read(manifest_path), read(model / 'training_protocol.json')
    trained, init_status = read(model / 'training_status.json'), read(initialization / 'status.json')
    if trained['status'] != 'complete' or trained['iteration'] != expected_iterations or init_status['status'] != 'complete':
        raise ValueError('Incomplete formal source: ' + str(model))
    for field, path in (('manifest_sha256', manifest_path), ('cameras_sha256', initialization / 'cameras.json')):
        if protocol[field] != digest(path):
            raise ValueError('Training input hash changed: ' + field)
    if protocol['seed'] != 42 or protocol.get('checkpoint') is not None or protocol['camera_optimization'] or protocol['exposure_optimization']:
        raise ValueError('Formal training seed/resume/camera recipe differs')
    if within(root, protocol['initialization']) != initialization or within(root, protocol['manifest']) != manifest_path:
        raise ValueError('Training paths do not match requested inputs')
    if baseline is not None:
        old = read(baseline)
        for key in ('pipeline', 'camera_optimization', 'exposure_optimization', 'seed'):
            if protocol[key] != old[key]:
                raise ValueError('Original recipe differs: ' + key)
        old_opt = dict(old['optimization']); old_opt['iterations'] = expected_iterations
        if protocol['optimization'] != old_opt:
            raise ValueError('Optimizer settings changed beyond stopping budget')
        ignored = {'source_path', 'model_path'}
        if ({k: v for k, v in protocol['model'].items() if k not in ignored}
                != {k: v for k, v in old['model'].items() if k not in ignored}):
            raise ValueError('Model settings differ from original protocol')
    if protocol['optimization']['position_lr_max_steps'] != 30000 or protocol['optimization']['densify_until_iter'] != 15000:
        raise ValueError('Original learning-rate/density schedules must remain unchanged')
    return manifest, protocol, init_status


def validation_rows(model, manifest, scene, method):
    names = [f['name'] for f in manifest['frames'] if f['split'] == 'val']
    if not names:
        raise ValueError('Main scenes require validation views')
    rows = []
    last_time = -1.0
    for step in STEPS:
        path = model / 'validation' / f'iteration_{step}.json'
        value = read(path)
        if value['iteration'] != step or value['split'] != 'val' or [v['name'] for v in value['views']] != names:
            raise ValueError('Validation coverage differs: ' + str(path))
        for metric in ('psnr', 'ssim'):
            close(value[metric], float(np.mean([v[metric] for v in value['views']])), 'Validation ' + metric)
        elapsed = nonnegative(value, 'gs_seconds')
        if elapsed <= last_time:
            raise ValueError('Clean cumulative checkpoint time must increase')
        last_time = elapsed
        metadata = read(model / f'point_cloud/iteration_{step}/metadata.json')
        ply = model / f'point_cloud/iteration_{step}/point_cloud.ply'
        if not ply.is_file() or ply.stat().st_size <= 0 or metadata['iteration'] != step:
            raise ValueError('Saved checkpoint missing: ' + str(ply))
        rows.append({'scene': scene, 'method': method, 'iteration': step, 'psnr': value['psnr'],
                     'ssim': value['ssim'], 'gs_seconds': elapsed, 'gaussian_count': value['gaussian_count'],
                     'preview_images': value['preview_images']})
        expected_previews = [names[i] for i in np.linspace(0, len(names)-1, min(3, len(names)), dtype=int)]
        if [p['name'] for p in value['preview_images']] != expected_previews:
            raise ValueError('Validation display views differ from fixed selection')
        for preview in value['preview_images']:
            for key in ('render', 'target'):
                path = within(model, preview[key])
                if not path.is_file():
                    raise ValueError('Missing validation stage image: ' + str(path))
    return rows


def sampled_best(rows):
    if [r['iteration'] for r in rows] != list(STEPS):
        raise ValueError('Expected exactly the eight fixed validation checkpoints')
    return max(rows, key=lambda r: (r['psnr'], -r['iteration']))


def load_main(root, config, scene, method):
    name = scene['scene']
    manifest_path = within(root, scene['manifest'])
    init = within(root, f"{config['initialization_root']}/{name}/{method}/repeat_00")
    model = within(root, f"{config['model_root']}/{name}/{method}/repeat_00")
    manifest, protocol, status = verify_protocol(root, manifest_path, init, model, expected_iterations=15000,
                                                baseline=within(root, scene['baseline_protocols'][method]))
    if protocol['validation_iterations'] != list(STEPS):
        raise ValueError('Training validation nodes changed')
    ir, tr = read(init / 'runtime.json'), read(model / 'runtime.json')
    if ir['status'] != 'complete' or tr['status'] != 'complete':
        raise ValueError('Runtime incomplete')
    accounting(ir, 'initialization_wall_seconds', ['init_seconds', 'excluded_diagnostic_seconds'], 'accounting_residual_seconds')
    accounting(tr, 'loop_wall_seconds', ['gs_seconds', 'intermediate_save_seconds', 'final_save_seconds',
                                        'excluded_diagnostics_seconds'], 'accounting_error_seconds')
    if ir['manifest_sha256'] != digest(manifest_path) or ir['method'] != method or ir['scene'] != name:
        raise ValueError('Initializer identity differs')
    if tr['protocol_sha256'] != digest(model / 'training_protocol.json'):
        raise ValueError('Timing protocol changed')
    if ir['output_sha256']['points.ply'] != protocol['points_sha256']:
        raise ValueError('Training point cloud does not match timed initialization')
    init_timing = clean_initialization_time(ir, status, method,
        [f['name'] for f in manifest['frames'] if f['split'] == 'train'])
    final_path = model / 'evaluation/test_15000/metrics.json'
    final = checked_metrics(final_path, manifest, method, 15000)
    vals = validation_rows(model, manifest, name, method)
    best = sampled_best(vals)
    selection = read(model / 'best_validation.json')
    selected_step = selection.get('iteration', selection.get('best_iteration'))
    if selected_step != best['iteration']:
        raise ValueError('Checkpoint selection is not validation-PSNR maximum with earliest tie')
    close(selection['psnr'], best['psnr'], 'Selected validation PSNR')
    close(selection['gs_seconds'], best['gs_seconds'], 'Selected checkpoint time')
    if (selection['manifest_sha256'] != digest(manifest_path)
            or selection['protocol_sha256'] != digest(model / 'training_protocol.json')
            or selection['chosen_after_training_iterations'] != 15000):
        raise ValueError('Selection source protocol differs')
    best_path = model / f"evaluation/test_{best['iteration']}/metrics.json"
    chosen = checked_metrics(best_path, manifest, method, best['iteration'])
    cams = read(init / 'cameras.json')['cameras']
    row = {'scene': name, 'method': method, 'iterations': 15000, 'seed': 42,
           **init_timing, 'gs_seconds': tr['gs_seconds'],
           'final_save_seconds': tr['final_save_seconds'], 'intermediate_save_seconds': tr['intermediate_save_seconds'],
           'diagnostics_seconds': tr['excluded_diagnostics_seconds'],
           'total_seconds': init_timing['initialization_seconds'] + tr['gs_seconds'] + tr['final_save_seconds'],
           'best_validation_iteration': best['iteration'], 'best_validation_psnr': best['psnr'],
           'validation_psnr_15000': vals[-1]['psnr'], 'best_validation_gs_seconds': best['gs_seconds'],
           'best_validation_gain': best['psnr'] - vals[-1]['psnr'],
           'initial_points': status['num_initial_points'], 'final_gaussians': final['gaussian_count'],
           'test_view_count': final['view_count'], 'gpu_uuid': tr['gpu_uuid'], 'gpu_name': tr['gpu_name'],
           'source_paths': {'manifest': str(manifest_path.relative_to(root)), 'initialization': str(init.relative_to(root)),
                            'model': str(model.relative_to(root)), 'final_metrics': str(final_path.relative_to(root)),
                            'best_metrics': str(best_path.relative_to(root))}}
    row.update({'test_' + k: final[k] for k in METRICS})
    row.update({'best_test_' + k: chosen[k] for k in METRICS})
    row.update(camera_errors(cams, manifest['frames'], final['pose_alignment']))
    curve = [json.loads(line) for line in (model / 'training_curve.jsonl').read_text().splitlines() if line.strip()]
    if [c['iteration'] for c in curve] != list(range(100, 15001, 100)):
        raise ValueError('Incomplete 15k training loss curve')
    for c in curve:
        for k in ('loss', 'l1', 'gs_seconds'):
            nonnegative(c, k)
    return row, vals


def load_reused(root, scene, method, model_path=None, *, initialization=None, manifest_path=None):
    model = within(root, model_path or str(Path(scene['baseline_protocols'][method]).parent))
    protocol = read(model / 'training_protocol.json')
    init = within(root, initialization or protocol['initialization'])
    manifest_path = within(root, manifest_path or scene['manifest'])
    manifest, protocol, status = verify_protocol(root, manifest_path, init, model, expected_iterations=30000)
    path = model / 'evaluation/test_15000/metrics.json'
    evaluation_method = read(init / 'cameras.json')['method']
    metric = checked_metrics(path, manifest, evaluation_method, 15000)
    metadata = read(model / 'point_cloud/iteration_15000/metadata.json')
    if metadata['iteration'] != 15000 or not (model / 'point_cloud/iteration_15000/point_cloud.ply').is_file():
        raise ValueError('Reused 15k checkpoint missing')
    row = {'scene': manifest['scene'], 'method': method, 'iterations': 15000, 'seed': 42,
           'provenance': 'Reused saved 15k model from the original 30k run; no retraining and no new clean runtime.',
           'initial_points': status['num_initial_points'], 'final_gaussians': metric['gaussian_count'],
           'source_paths': {'manifest': str(manifest_path.relative_to(root)), 'initialization': str(init.relative_to(root)),
                            'model': str(model.relative_to(root)), 'final_metrics': str(path.relative_to(root))},
           **{'test_' + k: metric[k] for k in METRICS}}
    return row, protocol


def collect(root, config_path, *, main_only=False):
    root = Path(root).resolve(); config = read(within(root, config_path))
    if [s['scene'] for s in config['scenes']] != list(SCENES) or config['methods'] != list(METHODS):
        raise ValueError('Expected three main scenes and four fixed methods')
    bundle = {'schema_version': 1, 'scope': 'main-only' if main_only else 'complete',
              'iterations': 15000, 'checkpoints': list(STEPS), 'runs': [], 'validation': [],
              'mip360': [], 'k_diagnostic': [], 'visual_selections': [],
              'policy': {'main': '12 fresh course runs, one initializer and one seed per scene/method; fixed 15k budget.',
                 'runtime': 'Fresh-model initialization + clean full 15k GS + final model save. Validation, intermediate model saving, preflight and GPU admission waiting excluded and recorded separately. At most two guarded GPU workers; not an isolated hardware benchmark.',
                 'initialization_correction': 'VGGT only: subtract status.timing_seconds.inference_input_plan from the raw runtime.init_seconds. This explicitly measured CPU image-content audit occurs before model loading, changes no inputs with reference=first and deduplication disabled, and was not included in the runtime exclusion total. The report verifies the audited source hashes and identity input order. Raw, subtracted and clean seconds remain separate in JSON/CSV; native model/image preprocessing is retained.',
                 'best': 'Maximum validation PSNR among eight prespecified nodes, earliest tie. The corresponding test score is reported only after selection. Time to that node is cumulative clean training time, not actual early-stopping savings.',
                 'schedule': 'Only maximum steps and checkpoint frequency change. Original LR schedule remains 30k and density control remains 500–15k.',
                 'metrics': 'PSNR, SSIM and LPIPS are computed per full view, then averaged equally over that scene/split. PSNR is the mean of per-view dB, not dB of pooled pixel MSE. Scenes are shown separately without a pooled cross-scene score.',
                 'camera_errors': 'Mean absolute relative error of fx/width and fy/height; rotation error after the same global train-fitted Sim(3) used for evaluation; camera-center RMSE divided by the reference training trajectory RMS radius. The alignment uses camera centers except for near-collinear reference trajectories, whose global rotation is constrained by the mean relative training-camera orientations.',
                 'mip360': 'Eight reused original 15k models. Brief supplementary quality comparison only; no new runtime, convergence or camera-error claim.',
                 'diagnostic': 'Separate reused matched VGGT/reference-K pair at 15k. Re-backprojected predicted depth with reference training K before step zero; no reference-pose conditioning of VGGT itself.',
                 'visuals': 'Fixed first/middle/last test views and identical center crop, independent of score. Stage plates use one fixed middle validation view.'}}
    for scene in config['scenes']:
        for method in METHODS:
            row, vals = load_main(root, config, scene, method)
            bundle['runs'].append(row); bundle['validation'].extend(vals)
    if main_only:
        bundle['policy']['mip360'] = 'Outside this main-only reproduction; no reused models loaded.'
        bundle['policy']['diagnostic'] = 'Outside this main-only reproduction; no reused models loaded.'
    else:
        load_supplements(root, config, bundle)
    all_quality = bundle['runs'] + bundle['mip360']
    deltas = []
    quality_scenes = SCENES if main_only else SCENES + ('mip360-counter', 'mip360-stump')
    for scene_name in quality_scenes:
        lookup = {r['method']: r for r in all_quality if r['scene'] == scene_name}
        deltas.append({'scene': scene_name, 'omega_minus_vggt_test_psnr': lookup['omega']['test_psnr'] - lookup['vggt']['test_psnr']})
    bundle['scaling_comparison'] = deltas
    bundle['source_audit'] = {'main_runs': len(bundle['runs']), 'main_checkpoints': len(bundle['validation']),
        'reused_mip_models': len(bundle['mip360']), 'reused_diagnostic_models': len(bundle['k_diagnostic']),
        'metrics_means_checked': True, 'training_recipe_checked': True,
        'selection_checked_without_test': True, 'clean_time_accounting_checked': True,
        'vggt_measured_input_plan_correction_checked': True,
        'large_model_hashes': 'Coordinator checks artifact content hashes; report checks existence/size and small protocol/input hashes.'}
    return bundle


def load_supplements(root, config, bundle):
    reused = config['reuse_evaluations']
    if len(reused) != 10 or any(r['iteration'] != 15000 for r in reused):
        raise ValueError('Expected eight Mip360 and two matched diagnostic checkpoints at 15k; use --main-only for the 12 fresh course runs alone')
    mip = [r for r in reused if r['kind'] == 'mip360-supplement']
    if [(r['scene'], r['method']) for r in mip] != [(s,m) for s in ('mip360-counter','mip360-stump') for m in METHODS]:
        raise ValueError('Mip360 supplementary configurations differ')
    for item in mip:
        row, _ = load_reused(root, item, item['method'], item['model'],
                             initialization=item['initialization'], manifest_path=item['manifest'])
        bundle['mip360'].append(row)
    diag = {r['condition']: r for r in reused if r['kind'] == 'reference-k-diagnostic'}
    if set(diag) != {'pred-k-pred-pose','ref-k-pred-pose'}:
        raise ValueError('Expected exactly the two requested reference-K conditions')
    item = diag['pred-k-pred-pose']
    base, base_protocol = load_reused(root, item, 'vggt', item['model'],
        initialization=item['initialization'], manifest_path=item['manifest'])
    item = diag['ref-k-pred-pose']
    ref, ref_protocol = load_reused(root, item, 'reference_k', item['model'],
        initialization=item['initialization'], manifest_path=item['manifest'])
    context = ref_protocol['initialization_context']
    if (context['kind'] != 'camera-depth-oracle' or context['variant'] != 'ref-k-pred-pose'
            or context['reference_usage'] != {'training_K': True, 'training_pose': False, 'heldout_fit_or_optimization': False}
            or context['evaluation_alignment_policy'] != 'normal_train_fit'):
        raise ValueError('Wrong reference-K diagnostic')
    if any(base_protocol[k] != ref_protocol[k] for k in ('optimization', 'pipeline', 'seed')):
        raise ValueError('Reference-K diagnostic is not a matched original pair')
    diagnostic_manifest = read(root / ref['source_paths']['manifest'])
    diagnostic_cameras = read(root / ref['source_paths']['initialization'] / 'cameras.json')['cameras']
    diagnostic_train = [f for f in diagnostic_manifest['frames'] if f['split'] == 'train']
    if ([c['name'] for c in diagnostic_cameras] != [f['name'] for f in diagnostic_train]
            or any(c['K'] != f['K_ref'] for c, f in zip(diagnostic_cameras, diagnostic_train))):
        raise ValueError('Reference-K diagnostic does not use the exact training reference intrinsics')
    bundle['k_diagnostic'] = [base, ref]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'figure.facecolor': 'white'})
    return plt


def finish(plt, fig, path, title, note=None):
    fig.suptitle(title, fontsize=15, fontweight='bold')
    if note:
        fig.text(.5, .01, note, ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, .045 if note else 0, 1, .95), h_pad=2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor='white'); plt.close(fig)


def charts(bundle, out):
    plt = plot_setup(); x = np.arange(4)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for j, scene in enumerate(SCENES):
        rows = [r for r in bundle['runs'] if r['scene'] == scene]
        init_ax, ax = axes[0,j], axes[1,j]
        init_values = [r['initialization_seconds'] for r in rows]
        init_ax.bar(x, init_values, color=[COLORS[m] for m in METHODS])
        for i, value in enumerate(init_values): init_ax.text(i, value, f'{value:.2f}', ha='center', va='bottom', fontsize=9)
        init_ax.set_title(SCENE_LABELS[scene]+' | initialization')
        init_ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=18); init_ax.set_ylabel('Seconds'); init_ax.margins(y=.18)
        bottom = np.zeros(4)
        for field, label, color in [('initialization_seconds', 'Initialization', '#D6A24A'),
                                    ('gs_seconds', '3DGS 15k', '#4A7BA7'), ('final_save_seconds', 'Final save', '#90B6A4')]:
            values = np.asarray([r[field] for r in rows]) / 60
            ax.bar(x, values, bottom=bottom, label=label, color=color); bottom += values
        for i, value in enumerate(bottom): ax.text(i, value, f'{value:.2f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(SCENE_LABELS[scene]+' | complete reconstruction'); ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=18)
        ax.set_ylabel('Minutes'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[1,0].legend(fontsize=8)
    finish(plt, fig, out / 'runtime_15k.png', 'Time to a saved 15k reconstruction',
           'One measurement per configuration. Validation and intermediate saving excluded; final save included.')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, scene in zip(axes, SCENES):
        rows = [r for r in bundle['runs'] if r['scene'] == scene]
        ax.bar(x-.18, [r['best_validation_gs_seconds']/60 for r in rows], .36, label='At validation-best node', color='#87B49B')
        ax.bar(x+.18, [r['gs_seconds']/60 for r in rows], .36, label='Full 15k training', color='#4A7BA7')
        for i, r in enumerate(rows): ax.text(i-.18, r['best_validation_gs_seconds']/60, f"{r['best_validation_iteration']//1000}k", ha='center', va='bottom', fontsize=9)
        ax.set_title(SCENE_LABELS[scene]); ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=18); ax.set_ylabel('Clean training minutes')
    axes[0].legend(fontsize=8)
    finish(plt, fig, out / 'time_to_validation_best.png', 'When was the best sampled validation result reached?',
           'Selection after all 15k steps, using validation PSNR only. These are elapsed times, not measured early-stopping savings.')
    metric_grid(plt, bundle['runs'], SCENES, out / 'quality_15k.png', 'Final test quality at 15k')
    if bundle['mip360']:
        metric_grid(plt, bundle['mip360'], ('mip360-counter', 'mip360-stump'), out / 'mip360_quality_15k.png',
                    'Mip-NeRF 360 supplement | reused original 15k models')
    for axis_name, xlabel, filename in [('iteration', 'Training steps (k)', 'validation_steps.png'),
                                        ('gs_seconds', 'Clean training time (min)', 'validation_time.png')]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
        for ax, scene in zip(axes, SCENES):
            for method in METHODS:
                values = [r for r in bundle['validation'] if r['scene'] == scene and r['method'] == method]
                divisor = 1000 if axis_name == 'iteration' else 60
                ax.plot([r[axis_name]/divisor for r in values], [r['psnr'] for r in values], marker='o', ms=4,
                        color=COLORS[method], label=LABELS[method])
            ax.set_title(SCENE_LABELS[scene]); ax.set_xlabel(xlabel); ax.set_ylabel('Validation PSNR (dB)'); ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',
                   bbox_to_anchor=(.5,.90),ncol=4,fontsize=9,frameon=False)
        finish(plt, fig, out / filename, 'Validation quality throughout the fixed 15k budget',
               'Same eight nodes for all methods. A low plateau is not evidence of a better reconstruction.')
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    fields = [('focal_mean_absolute_relative_error_percent', 'Focal error (%)'), ('rotation_mean_deg', 'Aligned rotation error (deg)'),
              ('nate_percent', 'Aligned camera-center error (%)')]
    for i, scene in enumerate(SCENES):
        rows = [r for r in bundle['runs'] if r['scene'] == scene]
        for ax, (field, label) in zip(axes[i], fields):
            values = [r[field] for r in rows]; ax.bar(x, values, color=[COLORS[m] for m in METHODS])
            ax.set_title(f'{SCENE_LABELS[scene]} | {label}', fontsize=11); ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=18)
            for j, value in enumerate(values): ax.text(j, value, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
            ax.margins(y=.18)
    finish(plt, fig, out / 'camera_errors.png', 'Camera diagnostics on the three course scenes',
           'One Sim(3) fitted on training cameras. Center error is normalized by reference-trajectory RMS radius; lower is better.')
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for j, scene in enumerate(SCENES):
        rows = [r for r in bundle['runs'] if r['scene'] == scene]
        for ax, first, second, label in [(axes[0,j], 'best_validation_psnr', 'validation_psnr_15000', 'Validation'),
                                        (axes[1,j], 'best_test_psnr', 'test_psnr', 'Test after validation selection')]:
            values=[r[first]-r[second] for r in rows]
            ax.bar(x,values,color=[COLORS[m] for m in METHODS]); ax.axhline(0,color='#475569',linewidth=.8)
            for i,(value,row) in enumerate(zip(values,rows)):
                text=f"{row['best_validation_iteration']//1000}k\n{value:+.3f}"
                ax.annotate(text,(i,value),xytext=(0,3 if value>=0 else -3),textcoords='offset points',
                            ha='center',va='bottom' if value>=0 else 'top',fontsize=8)
            ax.margins(y=.35)
            ax.set_title(f'{SCENE_LABELS[scene]} | {label}',fontsize=10)
            ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=18); ax.set_ylabel('Selected minus 15k PSNR (dB)')
    finish(plt, fig, out / 'selected_vs_15k.png', 'Earlier checkpoint versus 15k: how large is the difference?',
           'Node chosen only by validation PSNR; labels show step and score difference. Positive values favor the selected node.')


def metric_grid(plt, rows, scenes, path, title):
    fig, axes = plt.subplots(len(scenes), 3, figsize=(12.6, 3.1 * len(scenes)), squeeze=False)
    for i, scene in enumerate(scenes):
        chosen = [r for r in rows if r['scene'] == scene]
        for ax, metric, label in zip(axes[i], METRICS, ('PSNR (higher better)', 'SSIM (higher better)', 'LPIPS (lower better)')):
            values = [r['test_'+metric] for r in chosen]
            ax.bar(np.arange(4), values, color=[COLORS[m] for m in METHODS]); ax.set_title(f'{SCENE_LABELS[scene]} | {label}', fontsize=10)
            ax.set_xticks(np.arange(4), [LABELS[m] for m in METHODS], rotation=18); ax.margins(y=.20)
            for j, value in enumerate(values): ax.text(j, value, f'{value:.2f}' if metric=='psnr' else f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    finish(plt, fig, path, title)


def read_image(path, size=None):
    from PIL import Image
    with Image.open(path) as image: result = image.convert('RGB')
    if size is not None and result.size != tuple(size): raise ValueError('Image dimensions differ: ' + str(path))
    return result


def image_plate_grid(plt, columns, row_aspects, header_heights, *, cell_width=2.6):
    """Size every image cell from its native aspect, with small fixed gutters.

    An image's equal-aspect axes must not be squeezed into a shorter fixed
    figure: that would shrink each image and leave large horizontal blanks.
    All dimensions below are inches; numeric charts retain their own layout.
    """
    if len(row_aspects) != len(header_heights) or any(a <= 0 for a in row_aspects):
        raise ValueError('Invalid image-plate row geometry')
    margin, column_gap, row_gap, top, bottom = .16, .10, .12, .72, .54
    width = 2 * margin + columns * cell_width + (columns - 1) * column_gap
    heights = [cell_width / aspect for aspect in row_aspects]
    height = top + bottom + sum(heights) + sum(header_heights) + (len(heights) - 1) * row_gap
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((len(heights), columns), dtype=object)
    y = height - top
    for i, image_height in enumerate(heights):
        y -= header_heights[i] + image_height
        for j in range(columns):
            left = margin + j * (cell_width + column_gap)
            axes[i,j] = fig.add_axes([left / width, y / height, cell_width / width, image_height / height])
        y -= row_gap
    return fig, axes


def finish_image_plate(plt, fig, out, title, note):
    width, height = fig.get_size_inches()
    fig.text(.5, 1 - .12 / height, textwrap.fill(title, max(45, int(width * 7.7))),
             ha='center', va='top', fontsize=14, fontweight='bold')
    fig.text(.5, .12 / height, textwrap.fill(note, max(65, int(width * 14))),
             ha='center', va='bottom', fontsize=8.5, color='#475569')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor='white')
    plt.close(fig)


def render_plate(root, rows, out, *, views=3, title=None):
    from matplotlib.patches import Rectangle
    plt = plot_setup()
    manifest = read(root / rows[0]['source_paths']['manifest'])
    frames = [f for f in manifest['frames'] if f['split']=='test']
    indices = np.linspace(0, len(frames)-1, views, dtype=int).tolist()
    boxes=[]; aspects=[]
    for index in indices:
        frame=frames[index]; w,h=frame['width'],frame['height']
        box=tuple(round(v*s) for v,s in zip((.25,.25,.75,.75),(w,h,w,h)))
        boxes.append(box); aspects.extend((w/h,(box[2]-box[0])/(box[3]-box[1])))
    fig, axes = image_plate_grid(plt, len(rows)+1, aspects, [.45,.24]*views)
    selections = []
    for i, index in enumerate(indices):
        frame = frames[index]; size=(frame['width'], frame['height'])
        ref = read_image(within(root, frame['image_path']), size)
        images=[ref]; scores=[]
        for row in rows:
            metpath = root / row['source_paths']['final_metrics']; met=read(metpath)
            if met['per_view'][index]['name'] != frame['name']: raise ValueError('Render view ordering differs')
            images.append(read_image(metpath.parent/(Path(frame['name']).stem+'_render.png'), size))
            scores.append(met['per_view'][index]['psnr'])
        box=boxes[i]
        for j,image in enumerate(images):
            axes[2*i,j].imshow(image); axes[2*i+1,j].imshow(image.crop(box), interpolation='nearest')
            axes[2*i,j].add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#E8BD47',linewidth=1.4))
            label='Reference\n'+frame['name'] if j==0 else LABELS[rows[j-1]['method']]+f'\n{scores[j-1]:.2f} dB'
            axes[2*i,j].set_title(label,fontsize=10,pad=6)
            for ax in axes[2*i:2*i+2,j]: ax.set_axis_off()
        axes[2*i+1,0].set_title('Matching center crop',fontsize=9,pad=6)
        selections.append({'name':frame['name'],'test_index':index,'native_size':list(size),'crop_fraction':[.25,.25,.75,.75]})
    view_note='Fixed first test view' if views == 1 else 'Fixed first/middle/last test views'
    finish_image_plate(plt,fig,out,title or f"{SCENE_LABELS[rows[0]['scene']]} | 15k test views and matching detail crops",
           view_note+'; identical central crop. PSNR is for the full view, computed from float renders.')
    return selections


def stage_plate(root, rows, out):
    plt=plot_setup(); shown=(1000,3000,7000,11000,15000)
    manifest=read(root/rows[0]['source_paths']['manifest']); frames=[f for f in manifest['frames'] if f['split']=='val']
    # Matches np.linspace(0, N-1, 3, dtype=int), used by the training renderer.
    frame=frames[(len(frames)-1)//2]; size=(frame['width'],frame['height'])
    reference=read_image(within(root,frame['image_path']),size)
    fig,axes=image_plate_grid(plt,len(shown)+1,[size[0]/size[1]]*len(rows),[.45]*len(rows),cell_width=2.4)
    for i,row in enumerate(rows):
        model=root/row['source_paths']['model']; axes[i,0].imshow(reference)
        for j,step in enumerate(shown,1):
            record=read(model/f'validation/iteration_{step}.json')
            view=next(v for v in record['views'] if v['name']==frame['name'])
            folder=model/f'validation/iteration_{step}'
            path=folder/(Path(frame['name']).stem+'_render.png')
            axes[i,j].imshow(read_image(path,size)); axes[i,j].set_title(f'{step//1000}k\n{view["psnr"]:.2f} dB',fontsize=10,pad=6)
        axes[i,0].set_title(LABELS[row['method']]+'\nReference',fontsize=10,pad=6)
        for ax in axes[i]: ax.set_axis_off()
    finish_image_plate(plt,fig,out,f"{SCENE_LABELS[rows[0]['scene']]} | same validation view during training",
           f"Fixed middle validation view: {frame['name']}. Five display stages; all eight nodes appear in the curves.")
    return {'scene':rows[0]['scene'],'validation_view':frame['name'],'display_steps':list(shown)}


def publish(root, bundle, out):
    out.mkdir(parents=True,exist_ok=True)
    if bundle.get('scope') == 'main-only' and any((out/name).exists() for name in
            ('reference_k_15k.png', 'mip360_quality_15k.png', 'mip360_summary.csv', 'reference_k_summary.csv')):
        raise ValueError('Main-only output contains prior supplementary results; choose a separate output directory')
    charts(bundle,out)
    for scene in SCENES:
        rows=[r for r in bundle['runs'] if r['scene']==scene]
        selection=render_plate(root,rows,out/'renders'/f'{scene}.png')
        stage=stage_plate(root,rows,out/'stages'/f'{scene}.png')
        bundle['visual_selections'].append({'scene':scene,'test_views':selection,'stages':stage})
    if bundle['k_diagnostic']:
        bundle['diagnostic_visual_selection']=render_plate(root,bundle['k_diagnostic'],out/'reference_k_15k.png',views=1,
            title='Re10k | predicted intrinsics versus reference intrinsics at 15k')
    fields=['scene','method','iterations','initialization_seconds','initialization_raw_seconds',
        'initialization_input_plan_excluded_seconds','gs_seconds','final_save_seconds','total_seconds',
        'best_validation_iteration','best_validation_gs_seconds','best_validation_psnr','validation_psnr_15000',
        'test_psnr','test_ssim','test_lpips_vgg','best_test_psnr','best_test_ssim','best_test_lpips_vgg',
        'focal_mean_absolute_relative_error_percent','rotation_mean_deg','nate_percent']
    write_csv(out/'main_summary.csv',bundle['runs'],fields)
    write_csv(out/'validation.csv',bundle['validation'],['scene','method','iteration','psnr','ssim','gs_seconds','gaussian_count'])
    if bundle['mip360']:
        write_csv(out/'mip360_summary.csv',bundle['mip360'],['scene','method','iterations','test_psnr','test_ssim','test_lpips_vgg','provenance'])
    if bundle['k_diagnostic']:
        write_csv(out/'reference_k_summary.csv',bundle['k_diagnostic'],['scene','method','iterations','test_psnr','test_ssim','test_lpips_vgg','provenance'])
    write_json(out/'public_data.json',bundle)
    inventory=[{'path':str(p.relative_to(out)), 'bytes':p.stat().st_size} for p in sorted(out.rglob('*')) if p.is_file() and p.name!='report_files.json']
    write_json(out/'report_files.json',inventory)
    print(json.dumps({'status':'complete','scope':bundle.get('scope','complete'),'main_runs':len(bundle['runs']),
                      'mip360_reused':len(bundle['mip360']),'figures':sum(p['path'].endswith('.png') for p in inventory),
                      'output':str(out),'earlier_validation_best':sum(r['best_validation_iteration']<15000 for r in bundle['runs'])}))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config',default='configs/part1-budget15-v1.json')
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--redraw-public-data',type=Path,help='Regenerate only numeric charts from an existing published JSON')
    parser.add_argument('--main-only',action='store_true',help='Audit and report all 12 fresh course runs without old supplementary models')
    args=parser.parse_args(argv)
    if args.redraw_public_data:
        args.output_root.mkdir(parents=True,exist_ok=True)
        charts(read(args.redraw_public_data),args.output_root)
        return
    root=args.source_root.resolve()
    bundle=collect(root,args.config,main_only=args.main_only)
    publish(root,bundle,args.output_root.resolve())


if __name__=='__main__':
    main()
