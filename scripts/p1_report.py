#!/usr/bin/env python3
"""CPU-only, progress-safe aggregation of selected Part 1 experiments.

Reads only files resolved inside the selected new project root. Missing metrics
stay null/blank; test metrics are accepted only from complete 30,000-step runs.
Produces JSON/CSV plus validation and aligned reference-trajectory PNG panels.
"""
from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '4'

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from p1_train_support import fit_similarity

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('waymo-405841', 'dl3dv-2', 're10k-1')
METHODS = ('colmap', 'vggt', 'omega')
LABELS = {'colmap': 'COLMAP', 'vggt': 'VGGT', 'omega': 'VGGT-Omega'}
COLORS = {'colmap': '#2474b7', 'vggt': '#da8431', 'omega': '#238c70'}
FINAL_ITERATION = 30000
DEFAULT_PATHS = {'data_root': 'data/part1', 'initialization_root': 'initialization',
                 'model_root': 'outputs/part1'}


class ProjectFiles:
    def __init__(self, root):
        absolute = Path(os.path.abspath(root))
        self.root = absolute.resolve()
        if absolute != self.root:
            raise ValueError('Report project root may not redirect through a symlink')
        if str(self.root).startswith('/data/') and self.root != ROOT.resolve():
            raise ValueError('Server report root must be the new project workspace')
        self.warnings = []
        self.reads = {}

    def path(self, path):
        value = Path(path)
        if not value.is_absolute():
            value = self.root / value
        resolved = value.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f'Report access escapes the new project: {value}')
        if resolved.is_file() and resolved.stat().st_nlink > 1:
            raise ValueError(f'Report input/output may not be a hard link: {resolved}')
        return resolved

    def json(self, path):
        path = self.path(path)
        if not path.exists():
            return None
        try:
            raw = path.read_bytes()
            result = json.loads(raw)
            self.reads[str(path.relative_to(self.root))] = hashlib.sha256(raw).hexdigest()
            return result
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            self.warnings.append(f'{path.relative_to(self.root)}: temporarily unreadable ({error})')
            return None

    def glob(self, directory, pattern):
        directory = self.path(directory)
        return sorted(self.path(path) for path in directory.glob(pattern)) if directory.exists() else []

    def write_json(self, path, value):
        path = self.path(path)
        temporary = self.path(path.with_suffix('.json.partial'))
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(path)


def number(value):
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def nested(mapping, *keys):
    for key in keys:
        if not isinstance(mapping, dict):
            return None
        mapping = mapping.get(key)
    return mapping


def newest_workflows(files, paths=None):
    paths = paths or DEFAULT_PATHS
    expected = {key: files.path(value) for key, value in paths.items()}
    found = {}
    for path in files.glob('logs', '*/workflow.json'):
        workflow = files.json(path)
        if not isinstance(workflow, dict) or workflow.get('mode') not in ('initialize','train','evaluate'):
            continue
        # Pre-versioning workflow records belong only to the original defaults.
        # The same scene/method name must never import a different run's status.
        recorded = workflow.get('paths', DEFAULT_PATHS)
        try:
            matches = isinstance(recorded, dict) and all(
                key in recorded and files.path(recorded[key]) == value for key, value in expected.items())
        except (ValueError, TypeError, OSError):
            matches = False
        if not matches:
            continue
        for job in workflow.get('jobs', []):
            if not isinstance(job, dict):
                continue
            key = (workflow['mode'], job.get('name'))
            stamp = str(job.get('started_at', workflow.get('started_at', '')))
            if key not in found or stamp > found[key]['stamp']:
                found[key] = {'stamp': stamp, 'status': job.get('status'),
                              'returncode': job.get('returncode'), 'seconds': job.get('seconds'),
                              'workflow': str(path.relative_to(files.root))}
    return found


def camera_alignment(manifest, cameras, saved):
    if not isinstance(manifest, dict) or not isinstance(cameras, dict):
        return None, None
    entries = cameras.get('cameras', [])
    if isinstance(entries, dict):
        entries = [{'name': name, **camera} for name, camera in entries.items()]
    predicted = {entry['name']: entry for entry in entries}
    if len(predicted) != len(entries):
        raise ValueError('Duplicate predicted camera names')
    train = [frame for frame in manifest['frames'] if frame['split'] == 'train']
    if set(predicted) - {frame['name'] for frame in train}:
        raise ValueError('Initialized cameras include non-training frames')
    common = [frame for frame in train if frame['name'] in predicted]
    if len(common) < 3:
        return None, None
    names = [frame['name'] for frame in common]
    p = np.array([predicted[name]['c2w'] for name in names], dtype=float)
    r = np.array([frame.get('c2w_ref', frame['c2w']) for frame in common], dtype=float)
    # Recompute from the current camera file, then verify the training alignment
    # if present; report must never mix a stale transform with new cameras.
    fitted = fit_similarity(p, r)
    fitted['fit_names'] = names
    if saved:
        if saved.get('fit_names') != names or not np.isclose(saved['scale'], fitted['scale'], rtol=1e-7):
            raise ValueError('Saved training alignment disagrees with current initialized cameras')
        for field in ('rotation', 'translation'):
            if not np.allclose(saved[field], fitted[field], rtol=1e-7, atol=1e-7):
                raise ValueError(f'Saved training alignment {field} is stale')
    R, t, scale = np.asarray(fitted['rotation']), np.asarray(fitted['translation']), fitted['scale']
    aligned = scale * (p[:, :3, 3] @ R.T) + t
    full_reference = np.array([frame.get('c2w_ref', frame['c2w']) for frame in manifest['frames']])[:, :3, 3]
    return fitted, {'aligned_prediction_centers': aligned, 'reference_train_centers': r[:, :3, 3],
                    'reference_all_centers': full_reference, 'names': names}


def row_for_run(files, workflows, scene, method, paths=None):
    paths = paths or DEFAULT_PATHS
    initial = files.path(paths['initialization_root']) / scene / method
    output = files.path(paths['model_root']) / scene / method
    manifest_path = files.path(paths['data_root']) / scene / 'scene.json'
    manifest = files.json(manifest_path)
    init_status = files.json(initial / 'status.json') or {}
    training = files.json(output / 'training_status.json') or {}
    protocol = files.json(output / 'training_protocol.json') or {}
    registration = files.json(output / 'registration.json') or {}
    saved_alignment = files.json(output / 'alignment.json')
    cameras = files.json(initial / 'cameras.json')
    final = files.json(output / 'evaluation/test_30000/metrics.json')
    errors, notes = [], []
    if init_status.get('error'):
        errors.append('initialization: ' + str(init_status['error']))
    if training.get('error'):
        errors.append('training: ' + str(training['error']))
    if init_status.get('smoke'):
        errors.append('Smoke initialization found in main experiment path; excluded')
    latest = {mode: workflows.get((mode, f'{scene}-{method}'), {}) for mode in ('initialize','train','evaluate')}
    if latest['evaluate'].get('status') == 'failed':
        errors.append(f"evaluation workflow failed (returncode={latest['evaluate'].get('returncode')})")
    alignment, trajectory = None, None
    if not init_status.get('smoke'):
        try:
            alignment, trajectory = camera_alignment(manifest, cameras, saved_alignment)
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
            errors.append('pose alignment: ' + str(error))
    expected_train = sum(f['split']=='train' for f in manifest['frames']) if manifest else None
    expected_test = sum(f['split']=='test' for f in manifest['frames']) if manifest else None
    registered = number(registration.get('registered_training_cameras', init_status.get('num_registered_images')))
    requested = number(registration.get('requested_training_cameras', init_status.get('num_input_images',expected_train)))
    rate = registered / requested if registered is not None and requested else None
    final_valid = False
    if final:
        manifest_key = str(manifest_path.relative_to(files.root))
        cameras_key = str((initial / 'cameras.json').relative_to(files.root))
        inputs_match = (protocol.get('manifest_sha256') == files.reads.get(manifest_key)
                        and protocol.get('cameras_sha256') == files.reads.get(cameras_key)
                        and protocol.get('manifest_sha256') is not None)
        final_valid = (training.get('status') == 'complete' and training.get('iteration') == FINAL_ITERATION
            and init_status.get('status') in ('complete','partial_registration') and inputs_match
            and final.get('split') == 'test' and final.get('iteration') == FINAL_ITERATION
            and final.get('scene') == scene and final.get('method') == method
            and final.get('view_count') == expected_test and not init_status.get('smoke')
            and all(number(final.get(key)) is not None for key in ('psnr','ssim','lpips_vgg')))
        if not final_valid:
            errors.append('Final metrics present but completion/split/iteration/scene/method/count validation failed; excluded')
    if final_valid:
        state = 'complete' if rate == 1 else 'complete_partial_registration'
    elif training.get('status') == 'failed' or latest['train'].get('status') == 'failed':
        state = 'training_failed'
    elif init_status.get('status') == 'failed' or latest['initialize'].get('status') == 'failed':
        state = 'initialization_failed'
    elif latest['evaluate'].get('status') == 'failed':
        state = 'evaluation_failed'
    elif training.get('status') == 'complete' and training.get('iteration') == FINAL_ITERATION:
        state = 'evaluation_pending'
    elif training.get('status') == 'running':
        state = 'training_running'
    elif training.get('status') == 'complete':
        state = 'training_incomplete_budget'
    elif init_status.get('status') in ('complete','partial_registration'):
        state = 'training_pending'
    elif init_status.get('status') == 'running':
        state = 'initialization_running'
    else:
        state = 'pending'
    if init_status.get('smoke'):
        state = 'invalid_smoke_in_main_path'
    validation = []
    for path in files.glob(output / 'validation', 'iteration_*.json'):
        value = files.json(path)
        if not isinstance(value, dict) or value.get('split') != 'val':
            continue
        if number(value.get('iteration')) is None:
            continue
        validation.append({key: value.get(key) for key in ('iteration','psnr','ssim','wall_seconds',
            'wall_excluding_validation_seconds','training_gpu_seconds','validation_seconds','gaussian_count')})
    validation.sort(key=lambda value: value['iteration'])
    walls = [v['wall_seconds'] for v in validation if number(v.get('wall_seconds')) is not None]
    if any(b < a for a,b in zip(walls,walls[1:])):
        notes.append('Validation wall times reset across a resumed run; wall-time curve omitted')
    if protocol.get('checkpoint'):
        notes.append('Resumed training: reported wall time and peak memory may describe the latest process segment')
    if init_status.get('status') == 'running' or training.get('status') == 'running':
        notes.append('Running is last recorded status; report does not assert process liveness')
    init_seconds = number(nested(init_status,'timing_seconds','total'))
    train_seconds = number(training.get('wall_seconds'))
    eval_seconds = number(final.get('evaluation_seconds')) if final_valid else None
    stage_sum = init_seconds + train_seconds + eval_seconds if final_valid and all(x is not None for x in [init_seconds,train_seconds,eval_seconds]) else None
    row = {'scene': scene, 'method': method, 'status': state,
        'initialization_status': init_status.get('status','pending'), 'training_status': training.get('status','pending'),
        'training_iteration': number(training.get('iteration')),
        'requested_train_cameras': requested, 'registered_train_cameras': registered, 'registration_rate': rate,
        'initial_points': number(init_status.get('num_initial_points')),
        'test_view_count': final['view_count'] if final_valid else None,
        'test_psnr': number(final.get('psnr')) if final_valid else None,
        'test_ssim': number(final.get('ssim')) if final_valid else None,
        'test_lpips_vgg': number(final.get('lpips_vgg')) if final_valid else None,
        'ate_rmse_reference_units': number(nested(alignment,'ate_rmse_reference_units')),
        'ate_rmse_over_reference_rms_radius': number(nested(alignment,'ate_rmse_over_reference_rms_radius')),
        'rotation_mean_deg': number(nested(alignment,'rotation_mean_deg')),
        'rotation_median_deg': number(nested(alignment,'rotation_median_deg')),
        'initialization_seconds': init_seconds, 'training_wall_seconds': train_seconds,
        'training_validation_seconds': number(training.get('validation_seconds')),
        'evaluation_seconds': eval_seconds, 'completed_stage_seconds_sum': stage_sum,
        'initialization_peak_allocated_bytes': number(nested(init_status,'peak_torch_memory_bytes','allocated')),
        'initialization_peak_reserved_bytes': number(nested(init_status,'peak_torch_memory_bytes','reserved')),
        'training_peak_allocated_bytes': number(training.get('peak_allocated_bytes')),
        'training_peak_reserved_bytes': number(training.get('peak_reserved_bytes')),
        'evaluation_peak_allocated_bytes': number(final.get('peak_allocated_bytes')) if final_valid else None,
        'final_gaussians': number(final.get('gaussian_count')) if final_valid else None,
        'latest_validation_iteration': validation[-1]['iteration'] if validation else None,
        'latest_validation_psnr': number(validation[-1].get('psnr')) if validation else None,
        'latest_validation_ssim': number(validation[-1].get('ssim')) if validation else None,
        'errors': errors, 'notes': notes, 'validation': validation,
        'alignment': alignment, 'workflow_evidence': latest,
        'initialization_timing_breakdown_seconds': init_status.get('timing_seconds',{}),
        'missing_training_names': registration.get('missing_training_names',init_status.get('missing_images'))}
    return row, trajectory


def save_figure(files, fig, path):
    path = files.path(path)
    temp = files.path(path.with_suffix('.png.partial'))
    fig.savefig(temp, format='png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    temp.replace(path)


def plot_validation(files, rows, output, scenes=SCENES):
    for scene in scenes:
        fig, axes = plt.subplots(2, 2, figsize=(11,7.5), constrained_layout=True)
        fig.suptitle(f'{scene}: validation convergence (held-out test excluded)')
        for metric, axis_row in [('psnr',0),('ssim',1)]:
            for xkey, column in [('iteration',0),('wall_seconds',1)]:
                ax = axes[axis_row,column]
                drawn = False
                for row in rows:
                    if row['scene'] != scene:
                        continue
                    if xkey=='wall_seconds' and any('wall times reset' in note for note in row['notes']):
                        continue
                    points = [v for v in row['validation'] if number(v.get(metric)) is not None and number(v.get(xkey)) is not None]
                    if points:
                        x = [v[xkey]/60 if xkey=='wall_seconds' else v[xkey] for v in points]
                        ax.plot(x,[v[metric] for v in points],'-o',ms=4,color=COLORS[row['method']],label=LABELS[row['method']])
                        drawn = True
                ax.set_xlabel('Training process wall time (minutes)' if xkey=='wall_seconds' else 'Iteration')
                ax.set_ylabel('PSNR (dB)' if metric=='psnr' else 'SSIM')
                ax.grid(alpha=.25)
                if drawn:
                    ax.legend(fontsize=8)
                else:
                    ax.text(.5,.5,'Pending validation results',ha='center',va='center',transform=ax.transAxes,color='#666666')
        save_figure(files,fig,output/f'{scene}_validation.png')


def plot_trajectories(files, rows, trajectories, output, scenes=SCENES):
    for scene in scenes:
        fig = plt.figure(figsize=(14,5.9),constrained_layout=True)
        fig.suptitle(f'{scene}: one global train-fitted Sim(3); axes in reference units\n'
                     'nATE = ATE / matched training-reference RMS radius; coverage = registered / requested',
                     fontsize=12)
        # A separate caption row keeps metrics outside the 3-D tick/axis-label
        # bounding boxes, which vary with the trajectory range and view angle.
        layout = fig.add_gridspec(2,3,height_ratios=(1,.17),hspace=.12)
        available=[trajectories.get((scene,method)) for method in METHODS]
        available=[value for value in available if value is not None]
        limits = None
        if available:
            all_centers=np.concatenate([a for item in available for a in [item['aligned_prediction_centers'],item['reference_all_centers']]])
            lower,upper=all_centers.min(0),all_centers.max(0)
            center=(lower+upper)/2;radius=max(float(np.max(upper-lower))/2,1e-6)*1.05
            limits=(center-radius,center+radius)
        for index,method in enumerate(METHODS):
            ax=fig.add_subplot(layout[0,index],projection='3d')
            caption=fig.add_subplot(layout[1,index])
            caption.set_axis_off()
            row=next(row for row in rows if row['scene']==scene and row['method']==method)
            data=trajectories.get((scene,method))
            ax.set_title(LABELS[method]+f"\n{row['status'].replace('_',' ')}",fontsize=10)
            ax.set(xlabel='X',ylabel='Y',zlabel='Z')
            if data is None:
                ax.text2D(.5,.5,'No valid initialized trajectory',ha='center',transform=ax.transAxes)
                caption.text(.5,.5,'ATE / nATE unavailable',ha='center',va='center',fontsize=9,color='#666666')
                continue
            ref=data['reference_all_centers'];pred=data['aligned_prediction_centers']
            ax.plot(*ref.T,color='#777777',lw=1.5,label='Reference path')
            ax.plot(*pred.T,color=COLORS[method],lw=1,label='Aligned predicted train path')
            ax.scatter(*pred.T,color=COLORS[method],s=5)
            count=row['registered_train_cameras'];requested=row['requested_train_cameras'];ate=row['ate_rmse_reference_units']
            coverage=row['registration_rate'];nate=row['ate_rmse_over_reference_rms_radius']
            coverage_text=f'{100*coverage:.1f}%' if coverage is not None else 'unavailable'
            nate_text=f'{100*nate:.3f}%' if nate is not None else 'unavailable'
            caption.text(.5,.64,f'Train coverage: {count}/{requested} ({coverage_text})',
                         ha='center',va='center',fontsize=9)
            caption.text(.5,.25,f'ATE: {ate:.4g} ref. units  |  nATE: {nate_text}',
                         ha='center',va='center',fontsize=9)
            if limits:
                ax.set_xlim(limits[0][0],limits[1][0]);ax.set_ylim(limits[0][1],limits[1][1]);ax.set_zlim(limits[0][2],limits[1][2])
                ax.set_box_aspect((1,1,1))
            ax.legend(fontsize=7,loc='upper left')
        save_figure(files,fig,output/f'{scene}_trajectories.png')


def plot_final_metrics(files, rows, output, scenes=SCENES):
    fig,axes=plt.subplots(len(scenes),3,figsize=(12,3.35*len(scenes)),constrained_layout=True,squeeze=False)
    fig.suptitle('Final held-out test metrics at 30,000 iterations (pending values omitted)')
    for i,scene in enumerate(scenes):
        for j,(key,title) in enumerate([('test_psnr','PSNR (dB), higher better'),('test_ssim','SSIM, higher better'),('test_lpips_vgg','LPIPS-VGG, lower better')]):
            ax=axes[i,j];ax.set_title(f'{scene}\n{title}',fontsize=10)
            present=False
            for index,method in enumerate(METHODS):
                row=next(row for row in rows if row['scene']==scene and row['method']==method)
                if row[key] is not None:
                    value=row[key];ax.bar(index,value,color=COLORS[method]);ax.annotate(f'{value:.3f}',(index,value),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8);present=True
                else:
                    ax.text(index,.06,'pending' if not row['errors'] else 'unavailable',transform=ax.get_xaxis_transform(),ha='center',rotation=90,fontsize=8,color='#777777')
            ax.set_xticks(range(3),[LABELS[m] for m in METHODS],fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            if present:
                ax.margins(y=.17)
    save_figure(files,fig,output/'final_test_metrics.png')


def scene_diagnostics(files, data_root, scene):
    directory = files.path(data_root) / scene
    manifest = files.json(directory / 'scene.json')
    geometry = files.json(directory / 'diagnostics/geometry.json')
    result = {'manifest': str((directory / 'scene.json').relative_to(files.root)),
              'geometry_file': str((directory / 'diagnostics/geometry.json').relative_to(files.root)),
              'geometry': geometry, 'geometry_status': 'missing', 'split_counts': None,
              'raw_frame_count': None, 'excluded_count': None,
              'unique_content_counts_by_split': None, 'warnings': []}
    if manifest:
        frames = manifest.get('frames', [])
        result['raw_frame_count'] = len(frames)
        result['excluded_count'] = sum(f.get('split') == 'excluded' for f in frames)
        result['split_counts'] = {split: sum(f.get('split') == split for f in frames)
                                  for split in ('train', 'val', 'test')}
        result['unique_content_counts_by_split'] = nested(manifest, 'content_group_audit',
                                                         'unique_content_counts_by_split')
        train_ids = {f['frame_id'] for f in frames if f.get('split') == 'train' and 'frame_id' in f}
        if isinstance(geometry, dict):
            pairs = geometry.get('pairs', [])
            if any(not set(pair.get('frame_ids', [])).issubset(train_ids) for pair in pairs):
                result['geometry_status'] = 'invalid_nontraining_pairs'
                result['warnings'].append('Geometry diagnostic includes IDs outside the selected manifest training split')
                result['geometry'] = None
            else:
                result['geometry_status'] = 'available' if pairs else 'no_matched_pairs'
                result['warnings'].extend(geometry.get('warnings', []))
    return result


def plot_reference_geometry(files, diagnostics, output):
    for scene, record in diagnostics.items():
        fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        ax.set_title(f'{scene}: reference geometry checked against training-image matches')
        geometry = record['geometry'] or {}
        pairs = geometry.get('pairs', [])
        drawn = False
        for convention in ('c2w_opencv', 'w2c_opencv', 'c2w_opengl', 'w2c_opengl'):
            points = [(i, nested(pair, 'conventions', convention, 'median_sampson_px'))
                      for i, pair in enumerate(pairs)]
            points = [(i, value) for i, value in points if number(value) is not None]
            if points:
                ax.plot([p[0] for p in points], [p[1] for p in points], '-o', label=convention)
                drawn = True
        if drawn:
            ax.set_xticks(range(len(pairs)), ['-'.join(map(str, p['frame_ids'])) for p in pairs])
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, f"Geometry diagnostics: {record['geometry_status']}",
                    ha='center', va='center', transform=ax.transAxes, color='#666666')
        ax.set_xlabel('Original training frame pair')
        ax.set_ylabel('Median Sampson residual (diagnostic image pixels)')
        ax.grid(alpha=.25)
        save_figure(files, fig, output / f'{scene}_reference_geometry.png')


def generate(root, *, data_root='data/part1', initialization_root='initialization',
             model_root='outputs/part1', report_root='outputs/part1/report', scenes=SCENES):
    files=ProjectFiles(root)
    scenes = tuple(scenes)
    if not scenes or len(set(scenes)) != len(scenes) or any(scene not in SCENES for scene in scenes):
        raise ValueError('Select one or more unique supported scenes')
    paths = {key: str(files.path(value).relative_to(files.root)) for key, value in
             [('data_root', data_root), ('initialization_root', initialization_root), ('model_root', model_root)]}
    output=files.path(report_root);output.mkdir(parents=True,exist_ok=True)
    workflows=newest_workflows(files, paths)
    diagnostics = {scene: scene_diagnostics(files, paths['data_root'], scene) for scene in scenes}
    rows=[];trajectories={}
    for scene in scenes:
        for method in METHODS:
            row,trajectory=row_for_run(files,workflows,scene,method,paths)
            rows.append(row);trajectories[(scene,method)]=trajectory
    summary={'schema_version':1,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'root':str(files.root),'final_iteration':FINAL_ITERATION,'scenes':list(scenes),
        'paths':{**paths, 'report_root': str(output.relative_to(files.root))},
        'complete_runs':sum(row['status'].startswith('complete') for row in rows),'expected_runs':len(scenes)*len(METHODS),
        'policy':{'missing_values':'null in JSON and blank in CSV; never fabricated zeros',
            'test_metrics':'Only valid final test_30000 metrics from completed 30000-step training',
            'pose_alignment':'Training cameras only; one global Sim3; initialized camera coordinate system preserved',
            'runtime':'completed_stage_seconds_sum adds initialization, training process, and final evaluation; excludes shared data preparation and queue/guard waits',
            'memory':'Torch allocator peaks only; not total device memory; unavailable for CPU/COLMAP stages stays null',
            'running_status':'Recorded status only; no SSH or process-liveness probing'},
        'runs':rows,'data_diagnostics':diagnostics,'warnings':files.warnings,'input_sha256':files.reads}
    files.write_json(output/'summary.json',summary)
    complex_fields={'validation','alignment','workflow_evidence','initialization_timing_breakdown_seconds','missing_training_names'}
    fields=[key for key in rows[0] if key not in complex_fields]
    csv_path=files.path(output/'summary.csv');temp=files.path(output/'summary.csv.partial')
    with temp.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({key:' | '.join(row[key]) if isinstance(row[key],list) else row[key] for key in fields})
    temp.replace(csv_path)
    plot_validation(files,rows,output,scenes)
    plot_trajectories(files,rows,trajectories,output,scenes)
    plot_final_metrics(files,rows,output,scenes)
    plot_reference_geometry(files,diagnostics,output)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--data-root',type=Path,default=Path(DEFAULT_PATHS['data_root']))
    parser.add_argument('--initialization-root',type=Path,default=Path(DEFAULT_PATHS['initialization_root']))
    parser.add_argument('--model-root',type=Path,default=Path(DEFAULT_PATHS['model_root']))
    parser.add_argument('--report-root',type=Path,default=Path('outputs/part1/report'))
    parser.add_argument('--scenes',nargs='+',choices=SCENES,default=list(SCENES))
    args=parser.parse_args()
    result=generate(args.root,data_root=args.data_root,initialization_root=args.initialization_root,
                    model_root=args.model_root,report_root=args.report_root,scenes=args.scenes)
    print(json.dumps({'report':str(Path(result['root'])/result['paths']['report_root']),
                      'complete_runs':result['complete_runs'],'expected_runs':result['expected_runs'],
                      'states':{f"{r['scene']}/{r['method']}":r['status'] for r in result['runs']},
                      'warnings':result['warnings']},indent=2))


if __name__=='__main__':
    main()
