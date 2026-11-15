#!/usr/bin/env python3
"""CPU coordinator for the fresh 12-pair, fixed-15k Part 1 comparison.

Every GPU command remains a foreground child of the unchanged guard. A fixed
five-second gap follows each successful child, outside all measured intervals.
Resource refusals stop the worker; there is no automatic retry or GPU switching.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

from p1_runtime_batch import (checked, coordinator_lock, digest, guard_launched,
    read, relative, require_seconds, run_foreground, utcnow,
    validate_execution_environment, verify_frozen, write)

LOCAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = 'configs/part1-budget15-v1.json'
SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841')
METHODS = ('colmap', 'vggt', 'omega', 'da3')
CHECKPOINTS = (1000, 3000, 5000, 7000, 9000, 11000, 13000, 15000)
SHARED_FILES = (
    'scripts/activate.sh', 'scripts/run_gpu.sh', 'scripts/gpu_guard.py',
    'scripts/p1_runtime_batch.py', 'scripts/p1_runtime_initialize.py',
    'scripts/p1_budget15_batch.py', 'scripts/p1_budget15_launch.py',
    'scripts/p1_budget15_train.py', 'scripts/p1_budget15_clock.py',
    'scripts/p1_initialize.py', 'scripts/p1_da3_initialize.py',
    'scripts/p1_train.py', 'scripts/p1_train_support.py', 'scripts/p1_evaluate.py',
    'scripts/p1_colmap_io.py', 'scripts/p1_geometry.py', 'scripts/p1_split.py',
    'configs/reusable-assets.json', 'configs/part1-source-lock.json',
    'configs/part1-da3-source-assets.json',
)


def validate_config(config):
    for key, expected in {'schema_version': 1, 'methods': list(METHODS),
            'initializer_repetitions': 1, 'training_repetitions': 1,
            'training_initialization_repeat': 0, 'seed': 42, 'iterations': 15000,
            'max_points': 100000, 'confidence_drop': 0.2,
            'checkpoints': list(CHECKPOINTS)}.items():
        if config.get(key) != expected:
            raise ValueError('15k protocol drift: ' + key)
    identifier = config['experiment_id']
    if not re.fullmatch(r'part1-runtime15-v[1-9][0-9]*(?:-[a-z0-9]+)*', identifier):
        raise ValueError('Use a separate versioned 15k namespace')
    if config['initialization_root'] != 'initialization/' + identifier or config['model_root'] != 'outputs/' + identifier:
        raise ValueError('Outputs must use the dedicated new namespace')
    if [s['scene'] for s in config['scenes']] != list(SCENES):
        raise ValueError('Only the three course scenes are retrained')
    if config['resources'] != {'max_concurrent_gpu_jobs': 2, 'gpu': 'explicit_per_worker',
            'cpu_threads': 4, 'minimum_free_gib': 20, 'settle_seconds': 5}:
        raise ValueError('Expected two disjoint guarded workers and a five-second settling gap')
    for scene in config['scenes']:
        for name in [scene['manifest'], scene['expected_protocol'], scene['baseline_expected_protocol'],
                     *scene['baseline_protocols'].values()]:
            relative(name)
        if set(scene['baseline_protocols']) != set(METHODS):
            raise ValueError('Missing original baseline protocol')
        if scene['colmap_matching'] != 'sequential' or scene['loop_endpoints'] != (10 if scene['scene'] == 'dl3dv-2' else 0):
            raise ValueError('COLMAP matching differs from the original recipe')
        if scene['da3_ref_view_strategy'] != 'middle':
            raise ValueError('DA3 must use the original ray-pose middle reference')
    reused = config.get('reuse_evaluations', [])
    if len(reused) not in (0, 10):
        raise ValueError('Expected the eight Mip360 and two reference-K evaluations')
    for item in reused:
        if item['iteration'] != 15000 or item['kind'] not in ('mip360-supplement', 'reference-k-diagnostic'):
            raise ValueError('Only the requested existing 15k model evaluations may be reused')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', item['id']):
            raise ValueError('Unsafe reuse evaluation ID')
        for key in ('manifest', 'initialization', 'model'):
            relative(item[key])
    return config


def load_config(root, name=DEFAULT_CONFIG):
    path = checked(root, name)
    return validate_config(read(path)), {'path': relative(name), 'sha256': digest(path)}


def build_plan(config, meta, run_id, python='python', *, shard_count=1, shard_index=0, gpu='auto'):
    validate_config(config)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id) or run_id in ('.', '..'):
        raise ValueError('Run ID must be a name, not a path')
    if shard_count not in (1, 2) or not 0 <= shard_index < shard_count:
        raise ValueError('Expected one or two disjoint shards')
    if gpu != 'auto' and not re.fullmatch(r'[0-9]+', gpu):
        raise ValueError('GPU must be auto or a nonnegative physical index')
    if shard_count == 2 and gpu == 'auto':
        raise ValueError('Two workers require explicitly different GPUs')
    batch_dir = config['model_root'] + f'/batch/{run_id}/shard_{shard_index:02d}_of_{shard_count:02d}'
    jobs, pair_indices = [], []
    for scene_index, scene in enumerate(config['scenes']):
        for method_index, method in enumerate(METHODS):
            pair_index = scene_index * len(METHODS) + method_index
            if pair_index % shard_count != shard_index:
                continue
            pair_indices.append(pair_index)
            init = f"{config['initialization_root']}/{scene['scene']}/{method}/repeat_00"
            model = f"{config['model_root']}/{scene['scene']}/{method}/repeat_00"

            def add(stage, args, output):
                identifier = f"{scene['scene']}-{method}-{stage}"
                guard = f'{batch_dir}/{identifier}.guard.jsonl'
                child = [python, '-u', *args]
                if stage == 'initialize' and scene['scene'] == 'dl3dv-2' and method == 'da3':
                    # Preserve the original successful full-view allocator setting.
                    child = ['env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', *child]
                jobs.append({'id': identifier, 'pair_index': pair_index, 'stage': stage,
                    'scene': scene['scene'], 'method': method, 'manifest': scene['manifest'],
                    'baseline_protocol': scene['baseline_protocols'][method],
                    'expected_protocol': scene['expected_protocol'], 'initialization': init,
                    'model': model, 'output': output, 'child_command': child,
                    'command': ['bash', '--noprofile', '--norc', 'scripts/run_gpu.sh',
                                '--gpu', gpu, '--log', guard, '--', *child],
                    'log': f'{batch_dir}/{identifier}.log', 'guard_log': guard})

            args = ['scripts/p1_runtime_initialize.py', '--scene', scene['manifest'], '--method', method,
                    '--output', init, '--seed', '42', '--max-points', '100000', '--confidence-drop', '0.2']
            if method == 'colmap':
                args += ['--colmap-matching', 'sequential', '--overlap', '10', '--quadratic-overlap',
                         '--loop-endpoints', str(scene['loop_endpoints'])]
            if method == 'da3':
                args += ['--da3-ref-view-strategy', 'middle']
            add('initialize', args, init)
            add('train', ['scripts/p1_budget15_train.py', '--manifest', scene['manifest'],
                '--initialization', init, '--output', model, '--expected-protocol', scene['expected_protocol'],
                '--baseline-protocol', scene['baseline_protocols'][method], '--iterations', '15000', '--seed', '42'], model)
            for stage, step in [('evaluate_final', '15000'), ('evaluate_best', 'BEST')]:
                add(stage, ['scripts/p1_evaluate.py', '--manifest', scene['manifest'], '--initialization', init,
                    '--model', model, '--iteration', step, '--split', 'test'], model + '/evaluation/test_' + step)
    for index, item in enumerate(config.get('reuse_evaluations', [])):
        if index % shard_count != shard_index:
            continue
        identifier = 'reuse-' + item['id']
        guard = f'{batch_dir}/{identifier}.guard.jsonl'
        child = [python, '-u', 'scripts/p1_evaluate.py', '--manifest', item['manifest'],
            '--initialization', item['initialization'], '--model', item['model'],
            '--iteration', '15000', '--split', 'test']
        pair_indices.append(12 + index)
        jobs.append({'id': identifier, 'pair_index': 12 + index, 'stage': 'evaluate_reuse',
            'scene': item['scene'], 'method': item['method'], 'kind': item['kind'],
            'manifest': item['manifest'], 'initialization': item['initialization'], 'model': item['model'],
            'output': item['model'] + '/evaluation/test_15000', 'child_command': child,
            'command': ['bash', '--noprofile', '--norc', 'scripts/run_gpu.sh', '--gpu', gpu,
                        '--log', guard, '--', *child], 'guard_log': guard, 'log': f'{batch_dir}/{identifier}.log'})
    assert len(jobs) == (48 + len(config.get('reuse_evaluations', []))) // shard_count
    return {'schema_version': 1, 'run_id': run_id, 'config': meta, 'batch_dir': batch_dir,
        'shard_count': shard_count, 'shard_index': shard_index, 'pair_indices': pair_indices,
        'gpu': gpu, 'max_concurrent_gpu_jobs': 2, 'jobs': jobs,
        'scope': 'One fresh initialization and complete 15k training, final test and validation-selected test per pair.'}


def freeze_inputs(root, config, meta):
    names = set(SHARED_FILES) | {meta['path']}
    for scene in config['scenes']:
        names.update([scene['manifest'], scene['expected_protocol'], scene['baseline_expected_protocol'],
                      *scene['baseline_protocols'].values()])
        manifest = read(checked(root, scene['manifest']))
        counts = {s: sum(f['split'] == s for f in manifest['frames']) for s in ('train', 'val', 'test')}
        if counts != scene['counts'] or manifest['scene'] != scene['scene']:
            raise ValueError('Input split or scene changed')
        for frame in manifest['frames']:
            if frame['split'] not in ('train', 'val', 'test'):
                continue
            source = Path(frame['image_path'])
            image = source.resolve() if source.is_absolute() else checked(root, frame['image_path'])
            if Path(root).resolve() not in image.parents or not image.is_file():
                raise ValueError('Image missing or outside the new project')
        for baseline in scene['baseline_protocols'].values():
            if read(checked(root, baseline))['manifest_sha256'] != digest(checked(root, scene['manifest'])):
                raise ValueError('Baseline input split changed')
    for item in config.get('reuse_evaluations', []):
        names.update([item['manifest'], item['model'] + '/training_protocol.json',
            item['model'] + '/point_cloud/iteration_15000/metadata.json',
            item['initialization'] + '/cameras.json', item['initialization'] + '/points.ply'])
        protocol = read(checked(root, item['model'] + '/training_protocol.json'))
        if protocol['manifest_sha256'] != digest(checked(root, item['manifest'])):
            raise ValueError('Reused model manifest differs')
        for key, filename in [('cameras_sha256', 'cameras.json'), ('points_sha256', 'points.ply')]:
            if protocol[key] != digest(checked(root, item['initialization'] + '/' + filename)):
                raise ValueError('Reused model initialization differs')
        ply = checked(root, item['model'] + '/point_cloud/iteration_15000/point_cloud.ply')
        if not ply.is_file() or ply.stat().st_size == 0:
            raise ValueError('Reused 15k model is empty')
    snapshot = {name: digest(checked(root, name)) for name in sorted(names)}
    if snapshot[meta['path']] != meta['sha256']:
        raise ValueError('Config changed during preflight')
    return snapshot


def check_accounting(record, wall, terms, residual):
    require_seconds(record, [wall, *terms])
    difference = record[wall] - sum(record[key] for key in terms)
    error = record.get(residual)
    tolerance = max(1e-7, record[wall] * 1e-9)
    if not isinstance(error, (int, float)) or not math.isfinite(error) or abs(error) > tolerance or abs(difference) > tolerance:
        raise ValueError('Runtime accounting does not close')


def selected_validation(root, job):
    model = checked(root, job['model'])
    manifest = read(checked(root, job['manifest']))
    names = [f['name'] for f in manifest['frames'] if f['split'] == 'val']
    if not names:
        raise ValueError('Validation selection requires a validation set')
    candidates = []
    for step in CHECKPOINTS:
        row = read(model / f'validation/iteration_{step}.json')
        if row['iteration'] != step or row['split'] != 'val' or [v['name'] for v in row['views']] != names:
            raise ValueError('Validation coverage/order changed')
        require_seconds(row, ['gs_seconds'])
        for key in ('psnr', 'ssim'):
            values = [v[key] for v in row['views']]
            if not all(math.isfinite(v) for v in values) or not math.isclose(row[key], sum(values) / len(values), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError('Validation mean mismatch: ' + key)
        candidates.append(row)
    if any(a['gs_seconds'] > b['gs_seconds'] for a, b in zip(candidates, candidates[1:])):
        raise ValueError('Cumulative core times are not monotonic')
    best = max(candidates, key=lambda r: (r['psnr'], -r['iteration']))
    selected = read(model / 'best_validation.json')
    for key in ('iteration', 'psnr', 'ssim', 'gs_seconds'):
        if selected.get(key) != best[key]:
            raise ValueError('Recorded checkpoint is not the earliest validation-PSNR maximum: ' + key)
    return best['iteration']


def resolve_job(root, job):
    resolved = copy.deepcopy(job)
    if job['stage'].startswith('evaluate'):
        step = selected_validation(root, job) if job['stage'] == 'evaluate_best' else 15000
        resolved['selected_iteration'] = step
        resolved['reuse_final'] = job['stage'] == 'evaluate_best' and step == 15000
        resolved['output'] = job['model'] + f'/evaluation/test_{step}'
        for key in ('child_command', 'command'):
            command = resolved[key]
            command[command.index('--iteration') + 1] = str(step)
    return resolved


def validate_result(root, job):
    output = checked(root, job['output'])
    manifest_path = checked(root, job['manifest'])
    manifest = read(manifest_path)
    artifacts = []
    if job['stage'] == 'initialize':
        status, runtime = read(output / 'status.json'), read(output / 'runtime.json')
        cameras = read(output / 'cameras.json')
        names = [f['name'] for f in manifest['frames'] if f['split'] == 'train']
        if status['status'] != 'complete' or runtime['status'] != 'complete':
            raise ValueError('Initialization incomplete')
        if any(r['scene'] != job['scene'] or r['method'] != job['method'] for r in (status, runtime, cameras)):
            raise ValueError('Initialization scene/method differs')
        if [c['name'] for c in cameras['cameras']] != names or status['num_registered_images'] != len(names):
            raise ValueError('Initialization coverage/order differs')
        if status['input_manifest_sha256'] != digest(manifest_path) or runtime['manifest_sha256'] != digest(manifest_path):
            raise ValueError('Initializer manifest differs')
        check_accounting(runtime, 'initialization_wall_seconds', ['init_seconds', 'excluded_diagnostic_seconds'], 'accounting_residual_seconds')
        artifacts = [output / name for name in ('status.json', 'runtime.json', 'cameras.json', 'points.ply')]
    elif job['stage'] == 'train':
        status, runtime = read(output / 'training_status.json'), read(output / 'runtime.json')
        protocol, baseline = read(output / 'training_protocol.json'), read(checked(root, job['baseline_protocol']))
        if status['status'] != 'complete' or status['iteration'] != 15000 or runtime['status'] != 'complete' or runtime['iteration'] != 15000:
            raise ValueError('Training did not finish at 15k')
        check_accounting(runtime, 'loop_wall_seconds', ['gs_seconds', 'final_save_seconds',
            'intermediate_save_seconds', 'excluded_diagnostics_seconds'], 'accounting_error_seconds')
        expected_optimization = dict(baseline['optimization'], iterations=15000)
        if protocol['optimization'] != expected_optimization:
            raise ValueError('Optimizer changed beyond maximum executed steps')
        for key in ('pipeline', 'seed', 'camera_optimization', 'exposure_optimization'):
            if protocol[key] != baseline[key]:
                raise ValueError('Training recipe changed: ' + key)
        if protocol['validation_iterations'] != list(CHECKPOINTS) or protocol.get('checkpoint') is not None:
            raise ValueError('Expected fresh training with all eight validation checkpoints')
        if protocol['manifest_sha256'] != digest(manifest_path):
            raise ValueError('Training manifest differs')
        initialization = checked(root, job['initialization'])
        for key, name in [('cameras_sha256', 'cameras.json'), ('points_sha256', 'points.ply')]:
            if protocol[key] != digest(initialization / name):
                raise ValueError('Training initialization changed')
        if runtime['protocol_sha256'] != digest(output / 'training_protocol.json'):
            raise ValueError('Recorded training protocol hash differs')
        selected_validation(root, job)
        artifacts = [output / name for name in ('training_status.json', 'runtime.json', 'training_protocol.json',
            'best_validation.json', 'checkpoint_runtime.json')]
        checkpoint_times = read(output / 'checkpoint_runtime.json')
        if checkpoint_times != runtime['checkpoint_timings'] or set(checkpoint_times) != {str(s) for s in CHECKPOINTS}:
            raise ValueError('Checkpoint runtime records differ')
        val_names = [f['name'] for f in manifest['frames'] if f['split'] == 'val']
        preview_names = [val_names[i] for i in (0, (len(val_names) - 1) // 2, len(val_names) - 1)]
        for step in CHECKPOINTS:
            directory = output / f'point_cloud/iteration_{step}'
            metadata = read(directory / 'metadata.json')
            if metadata['iteration'] != step or metadata['gaussian_count'] <= 0 or not 0 <= metadata['active_sh_degree'] <= 3:
                raise ValueError('Saved checkpoint metadata invalid')
            artifacts += [directory / 'point_cloud.ply', directory / 'metadata.json', output / f'validation/iteration_{step}.json']
            previews = read(output / f'validation/iteration_{step}.json')['preview_images']
            if [row['name'] for row in previews] != preview_names:
                raise ValueError('Prespecified validation preview views differ')
            for preview in previews:
                for key in ('render', 'target'):
                    path = checked(output, preview[key])
                    if path.suffix != '.png':
                        raise ValueError('Expected PNG checkpoint previews')
                    artifacts.append(path)
    else:
        metrics = read(output / 'metrics.json')
        names = [f['name'] for f in manifest['frames'] if f['split'] == 'test']
        if (metrics['split'] != 'test' or metrics['iteration'] != job['selected_iteration'] or
                metrics['scene'] != job['scene'] or metrics['method'] != job['method'] or
                metrics['view_count'] != len(names) or [v['name'] for v in metrics['per_view']] != names):
            raise ValueError('Test evaluation coverage or checkpoint differs')
        for key in ('psnr', 'ssim', 'lpips_vgg'):
            values = [v[key] for v in metrics['per_view']]
            if not all(math.isfinite(v) for v in values) or not math.isclose(metrics[key], sum(values) / len(values), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError('Test metric mean differs')
        artifacts = [output / 'metrics.json']
        if job['stage'] == 'evaluate_best':
            artifacts.append(checked(root, job['model']) / 'best_validation.json')
        if job['stage'] == 'evaluate_reuse':
            model = checked(root, job['model'])
            protocol = read(model / 'training_protocol.json')
            initialization = checked(root, job['initialization'])
            if protocol['manifest_sha256'] != digest(manifest_path):
                raise ValueError('Reused model input changed')
            for field, filename in [('cameras_sha256', 'cameras.json'), ('points_sha256', 'points.ply')]:
                if protocol[field] != digest(initialization / filename):
                    raise ValueError('Reused model initialization changed')
            artifacts += [model / 'training_protocol.json', model / 'point_cloud/iteration_15000/point_cloud.ply',
                model / 'point_cloud/iteration_15000/metadata.json']
    for path in artifacts:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Required artifact missing/empty: ' + str(path))
    return {path.relative_to(root).as_posix(): digest(path) for path in artifacts}


def execute(plan, config, root, *, resume=False, max_pairs=None):
    root = Path(root).resolve()
    validate_execution_environment(root)
    batch_dir = checked(root, plan['batch_dir'], exists=False)
    status_path = batch_dir / 'status.json'
    with ExitStack() as locks:
        for pair in plan['pair_indices']:
            locks.enter_context(coordinator_lock(checked(root, config['model_root'] + f'/.pair-{pair:02d}.lock', exists=False)))
        frozen = freeze_inputs(root, config, plan['config'])
        if resume:
            state = read(status_path)
            if state['plan'] != plan or state['frozen_sha256'] != frozen:
                raise ValueError('Resume source, input or plan changed')
            if state['status'] not in ('ready_for_review', 'blocked_resource', 'complete'):
                raise ValueError('Failed/interrupted jobs require investigation before a new run')
        else:
            batch_dir.mkdir(parents=True, exist_ok=False)
            state = {'schema_version': 1, 'plan': plan, 'config_snapshot': config, 'frozen_sha256': frozen,
                'created_at': utcnow(), 'jobs': {j['id']: {'status': 'pending', 'attempts': []} for j in plan['jobs']}}
        state.update(status='running', pid=os.getpid(), resumed_at=utcnow() if resume else None)
        write(status_path, state)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            environment[name] = '4'
        performed_pairs = 0
        for planned in plan['jobs']:
            record = state['jobs'][planned['id']]
            if record['status'] == 'complete':
                job = resolve_job(root, planned)
                if validate_result(root, job) != record['artifact_sha256']:
                    raise ValueError('Completed artifacts changed: ' + job['id'])
                continue
            if max_pairs is not None and performed_pairs >= max_pairs:
                state.update(status='ready_for_review', current_job=None, finished_at=utcnow())
                write(status_path, state)
                return 0
            verify_frozen(root, frozen)
            job = resolve_job(root, planned)
            state['current_job'] = job['id']
            if job.get('reuse_final'):
                record.update(status='complete', selected_iteration=15000, reused_final=True,
                    artifact_sha256=validate_result(root, job), finished_at=utcnow())
                performed_pairs += 1
                write(status_path, state)
                continue
            output = checked(root, job['output'], exists=False)
            if output.exists():
                raise FileExistsError('Refusing to overwrite stage output: ' + str(output))
            free = shutil.disk_usage(root).free
            if free < config['resources']['minimum_free_gib'] * 1024**3:
                state.update(status='blocked_resource', resource_reason='insufficient_free_disk', free_bytes=free)
                write(status_path, state)
                return 3
            number = len(record['attempts'])
            suffix = f'.attempt{number:02d}' if number else ''
            log = checked(root, job['log'] + suffix, exists=False)
            guard = checked(root, job['guard_log'] + suffix, exists=False)
            command = list(job['command'])
            command[command.index('--log') + 1] = guard.relative_to(root).as_posix()
            attempt = {'started_at': utcnow(), 'status': 'running', 'command': command,
                'log': log.relative_to(root).as_posix(), 'guard_log': guard.relative_to(root).as_posix()}
            if job['stage'] == 'evaluate_reuse':
                source_ply = checked(root, job['model'] + '/point_cloud/iteration_15000/point_cloud.ply')
                attempt['source_model_sha256'] = digest(source_ply)
            record['attempts'].append(attempt)
            record.update(status='running', selected_iteration=job.get('selected_iteration'))
            write(status_path, state)
            start = time.perf_counter()

            def on_start(pid):
                attempt['guard_pid'] = pid
                write(status_path, state)
                print(json.dumps({'event': 'stage_start', 'job': job['id'], 'guard_pid': pid}), flush=True)

            try:
                with log.open('x', encoding='utf-8') as handle:
                    code = run_foreground(command, handle, root, environment, on_start)
                if code == 0:
                    record['artifact_sha256'] = validate_result(root, job)
                    if job['stage'] == 'evaluate_reuse' and record['artifact_sha256'][source_ply.relative_to(root).as_posix()] != attempt['source_model_sha256']:
                        raise ValueError('Reused 15k model changed during evaluation')
            except Exception as error:
                attempt['error'] = repr(error)
                code = 1
            attempt.update(returncode=code, finished_at=utcnow(), supervisor_wall_seconds=time.perf_counter() - start)
            if code:
                refused = code in (2, 3) and not guard_launched(guard) and not output.exists()
                attempt['status'] = 'resource_refused' if refused else 'failed'
                record['status'] = 'pending' if refused else 'failed'
                state.update(status='blocked_resource' if refused else 'failed', finished_at=utcnow())
                write(status_path, state)
                return code
            attempt['status'] = record['status'] = 'complete'
            if job['stage'] == 'evaluate_best':
                performed_pairs += 1
            write(status_path, state)
            print(json.dumps({'event': 'stage_complete', 'job': job['id']}), flush=True)
            # A fixed delay permits the previous utilization reporting interval
            # to expire. The next guard still performs all normal admission checks.
            time.sleep(config['resources']['settle_seconds'])
        state.update(status='complete', current_job=None, finished_at=utcnow())
        write(status_path, state)
        return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=LOCAL_ROOT)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-pairs', type=int, help='Pause after this many newly completed scene/method pairs')
    parser.add_argument('--shard-count', type=int, choices=(1, 2), default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--gpu', default='auto')
    args = parser.parse_args(argv)
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error('--max-pairs must be positive')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.root.resolve()
    config, meta = load_config(root, args.config)
    plan = build_plan(config, meta, args.run_id, python='python' if args.dry_run else sys.executable,
        shard_count=args.shard_count, shard_index=args.shard_index, gpu=args.gpu)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return execute(plan, config, root, resume=args.resume, max_pairs=args.max_pairs)


if __name__ == '__main__':
    raise SystemExit(main())
