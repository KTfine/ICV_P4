#!/usr/bin/env python3
"""Configuration-driven Re10k coordinator, launched through the CPU entrypoint.

Each GPU command, including COLMAP SIFT extraction/matching, runs in the
foreground under its own run_gpu.sh guard. CPU preparation never exposes a GPU.
--dry-run only prints commands and hashes.
Keep this coordinator in the foreground; it never detaches a child command.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = 'configs/part1-re10k-v2.json'
FROZEN_PATHS = {'data_root': 'data/part1-re10k-v2',
                'initialization_root': 'initialization/part1-re10k-v2',
                'model_root': 'outputs/part1-re10k-v2'}


def write(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError(f'Expected a project-relative POSIX path: {value}')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or str(path) != value:
        raise ValueError(f'Unsafe/noncanonical project path: {value}')
    return value


def require_values(actual, expected, label):
    for key, value in expected.items():
        if actual.get(key) != value or (isinstance(value, bool) and type(actual.get(key)) is not bool):
            raise ValueError(f'{label} protocol drift: {key}')


def validate_config(config):
    """Reject stale/unsupported protocols rather than silently filling defaults."""
    require_values(config, {'schema_version': 2, 'scenes': ['re10k-1'],
                           'methods': ['colmap', 'vggt', 'omega'], 'paths': FROZEN_PATHS}, 'Re10k')
    require_values(config['split'], {'policy': 'fixed-holdout', 'val_mod10': 8, 'test_mod10': 5,
        'sparse_train_stride': 30, 'expected_counts': {'train': 185, 'val': 28, 'test': 28},
        'expected_excluded_count': 38, 'expected_raw_frame_count': 279, 'expected_unique_contents': 177,
        'expected_unique_active_contents': {'train': 121, 'val': 28, 'test': 28}}, 'Split')
    require_values(config['initialization'], {'seed': 42, 'max_points': 100000, 'confidence_drop': .2}, 'Initialization')
    require_values(config['initialization']['colmap'], {'pycolmap_version': '4.2.1', 'device': 'cuda',
        'camera_model': 'SIMPLE_PINHOLE', 'seed': 42, 'max_num_features': 8192, 'sequential_overlap': 10,
        'quadratic_overlap': True, 'loop_detection': False, 'loop_endpoints': 0,
        'mapper_max_runtime_seconds': 1800, 'ba_refine_focal_length': True,
        'ba_refine_principal_point': False, 'ba_refine_extra_params': False}, 'COLMAP')
    require_values(config['training'], {'iterations': 30000, 'seed': 42, 'sh_degree': 3, 'lambda_dssim': .2,
        'densify_from_iter': 500, 'densify_until_iter': 15000, 'densification_interval': 100,
        'validation_iterations': [1000, 3000, 7000, 15000, 30000], 'pose_optimization': False,
        'depth_supervision': False, 'exposure_optimization': False}, 'Training')
    require_values(config['evaluation'], {'default_split': 'val', 'final_test_iteration': 30000}, 'Evaluation')
    require_values(config['resources'], {'gpu_limit': 1, 'gpu_guard_required': True, 'cpu_threads': 4,
        'gpu_index': 0, 'cpu_preparation_cuda_visible_devices': ''}, 'Resources')
    require_values(config['image_policy'], {'native_width': 256, 'native_height': 256}, 'Image')
    return config


def load_config(path=DEFAULT_CONFIG, project_root=LOCAL_ROOT):
    project_root = Path(project_root).resolve()
    path = Path(path)
    resolved = (path if path.is_absolute() else project_root / path).resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError('Configuration must live inside the new project')
    raw = resolved.read_bytes()
    config = validate_config(json.loads(raw))
    return config, {'path': resolved.relative_to(project_root).as_posix(),
                    'sha256': hashlib.sha256(raw).hexdigest()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'initialize', 'train', 'evaluate'], required=True)
    parser.add_argument('--config', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--scenes', nargs='+', help='A subset of config scenes; currently Re10k only')
    parser.add_argument('--methods', nargs='+', help='A subset of config methods')
    parser.add_argument('--run-id', help='Required for execution; immutable log directory name')
    parser.add_argument('--eval-split', choices=['val', 'test'], default=None)
    parser.add_argument('--dry-run', action='store_true')
    for key in FROZEN_PATHS:
        parser.add_argument('--' + key.replace('_', '-'), default=None)
    return parser.parse_args(argv)


def build_plan(args, config, config_meta, *, python_executable='python'):
    validate_config(config)
    relative_path(config_meta['path'])
    scenes, methods = args.scenes or config['scenes'], args.methods or config['methods']
    if not scenes or len(set(scenes)) != len(scenes) or set(scenes) - set(config['scenes']):
        raise ValueError('Only the configured Re10k scene can be selected')
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(config['methods']):
        raise ValueError('Unknown or repeated method')
    for key, value in config['paths'].items():
        if getattr(args, key) not in (None, value):
            raise ValueError(f'{key} override conflicts with the frozen configuration')
    if args.mode != 'evaluate' and args.eval_split is not None:
        raise ValueError('--eval-split only applies to evaluate mode')
    if args.mode == 'prepare' and args.methods is not None:
        raise ValueError('Preparation is shared by all methods; omit --methods')
    if args.run_id is not None and (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_id)
                                    or args.run_id in ('.', '..')):
        raise ValueError('Use a simple run ID, not a path')
    if not args.dry_run and not args.run_id:
        raise ValueError('--run-id is required for actual execution')
    split = args.eval_split or config['evaluation']['default_split']
    paths, init = config['paths'], config['initialization']
    colmap, training = init['colmap'], config['training']
    jobs = []

    def add(name, command, device):
        child = [python_executable, '-u'] + command
        launch = (['bash', '--noprofile', '--norc', 'scripts/run_gpu.sh', '--gpu',
                   str(config['resources']['gpu_index']), '--'] + child) if device == 'gpu' else child
        jobs.append({'name': name, 'device': device, 'script': command[0],
                     'child_command': child, 'command': launch})

    for scene in scenes:
        manifest = f"{paths['data_root']}/{scene}/scene.json"
        if args.mode == 'prepare':
            add(scene + '-prepare', ['scripts/p1_prepare.py', '--scene', scene,
                '--source-root', 'data/course', '--output-root', paths['data_root'],
                '--split-policy', config['split']['policy'], '--val-mod10', str(config['split']['val_mod10']),
                '--sparse-stride', str(config['split']['sparse_train_stride'])], 'cpu')
            continue
        for method in methods:
            initialization = f"{paths['initialization_root']}/{scene}/{method}"
            model = f"{paths['model_root']}/{scene}/{method}"
            if args.mode == 'initialize':
                command = ['scripts/p1_initialize.py', '--scene', manifest, '--method', method,
                    '--output', initialization, '--max-points', str(init['max_points']),
                    '--confidence-drop', str(init['confidence_drop']),
                    '--seed', str(colmap['seed'] if method == 'colmap' else init['seed'])]
                if method == 'colmap':
                    command += ['--colmap-device', colmap['device'], '--colmap-camera-model', colmap['camera_model'],
                        '--colmap-max-features', str(colmap['max_num_features']),
                        '--overlap', str(colmap['sequential_overlap']), '--quadratic-overlap',
                        '--loop-endpoints', str(colmap['loop_endpoints']),
                        '--colmap-max-runtime-seconds', str(colmap['mapper_max_runtime_seconds'])]
                device = 'gpu'
            elif args.mode == 'train':
                command = ['scripts/p1_train.py', '--manifest', manifest, '--initialization', initialization,
                    '--output', model, '--iterations', str(training['iterations']),
                    '--seed', str(training['seed']), '--expected-protocol', config_meta['path']]
                device = 'gpu'
            else:
                command = ['scripts/p1_evaluate.py', '--manifest', manifest, '--initialization', initialization,
                    '--model', model, '--split', split, '--iteration', str(config['evaluation']['final_test_iteration'])]
                device = 'gpu'
            add(f'{scene}-{method}', command, device)
    return {'run_id': args.run_id, 'mode': args.mode, 'config': config_meta, 'paths': paths,
        'scenes': scenes, 'methods': methods, 'evaluation_split': split,
        'gpu_index': config['resources']['gpu_index'], 'coordinator_entrypoint': 'p4.ps1 -Action cpu',
        'cuda_visible_devices': '', 'jobs': jobs}


def project_path(root, path):
    resolved = (root / relative_path(path)).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f'Runtime path escapes the new project: {path}')
    return resolved


def verify_prepared_data(root, config, scenes):
    """Verify actual manifest/images on CPU before a reconstruction GPU starts."""
    from p1_split import split_protocol, validate_split_isolation
    from p1_train_support import validate_split_content
    expected = config['split']
    for scene in scenes:
        path = project_path(root, f"{config['paths']['data_root']}/{scene}/scene.json")
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('scene') != scene or manifest.get('split_protocol') != split_protocol(
                expected['policy'], expected['val_mod10'], expected['sparse_train_stride']):
            raise ValueError('Prepared scene has the wrong split protocol')
        frames = manifest['frames']
        if [f['frame_id'] for f in frames] != list(range(expected['expected_raw_frame_count'])):
            raise ValueError('Original frame IDs must all remain in order')
        counts = Counter(f['split'] for f in frames)
        if dict(counts) != {**expected['expected_counts'], 'excluded': expected['expected_excluded_count']}:
            raise ValueError(f'Actual repaired split counts disagree: {dict(counts)}')
        for f in frames:
            rank = f['frame_id']
            if (f['width'], f['height']) != (256, 256):
                raise ValueError('Re10k image resolution changed')
            for partition, residue in [('val', expected['val_mod10']), ('test', expected['test_mod10'])]:
                if (f['split'] == partition) != (rank % 10 == residue):
                    raise ValueError('A uniform held-out anchor was moved or expanded')
            if rank % expected['sparse_train_stride'] == 0 and f['split'] != 'train':
                raise ValueError('A protected sparse training input was removed')
        validate_split_isolation(frames)
        validate_split_content(frames, project_root=root, split_protocol=manifest.get('split_protocol'))
        unique = {f['image_pixel_sha256'] for f in frames}
        by_split = {s: len({f['image_pixel_sha256'] for f in frames if f['split'] == s}) for s in ('train', 'val', 'test')}
        if len(unique) != expected['expected_unique_contents'] or by_split != expected['expected_unique_active_contents']:
            raise ValueError('Actual unique-content counts disagree with the frozen audit')


def run_foreground(command, handle, environment, on_start):
    """Forward interruption only to our own child/session, then reap it."""
    child, interrupted = None, []

    def forward(signum, _frame=None):
        interrupted.append(signum)
        if child is not None and child.poll() is None:
            if os.name == 'posix':
                os.killpg(child.pid, signum)
            else:
                child.terminate()

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, forward)
    try:
        child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=environment, start_new_session=(os.name == 'posix'))
        on_start(child.pid)
        if interrupted:
            forward(interrupted[-1])
        result = child.wait()
        return 128 + interrupted[-1] if interrupted else result
    finally:
        if child is not None and child.poll() is None:
            forward(signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if os.name == 'posix':
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()
                child.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def execute_plan(plan, config, *, root=ROOT):
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise RuntimeError('Launch coordinator through p4.ps1 -Action cpu, outside a GPU guard')
    root = Path(root).resolve()
    config_path = project_path(root, plan['config']['path'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != plan['config']['sha256']:
        raise ValueError('Configuration changed after the plan was created')
    for path in plan['paths'].values():
        project_path(root, path)
    for job in plan['jobs']:
        project_path(root, job['script'])
    if plan['mode'] != 'prepare':
        verify_prepared_data(root, config, plan['scenes'])
    logs = project_path(root, 'logs/' + plan['run_id'])
    logs.mkdir(parents=True, exist_ok=False)
    status = {**plan, 'pid': os.getpid(), 'started_at': datetime.now(timezone.utc).isoformat(),
              'status': 'running', 'jobs': [], 'protocol_snapshot': config}
    status_path = logs / 'workflow.json'
    write(status_path, status)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        environment[name] = '4'
    previous_directory = Path.cwd()
    os.chdir(root)
    try:
        for job in plan['jobs']:
            logfile = logs / (job['name'] + '.log')
            record = {**job, 'script_sha256': hashlib.sha256(project_path(root, job['script']).read_bytes()).hexdigest(),
                'log': str(logfile), 'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat()}
            status['jobs'].append(record)
            write(status_path, status)
            started = time.perf_counter()

            def record_pid(pid):
                record['pid'] = pid
                record['pid_role'] = 'gpu_guard' if job['device'] == 'gpu' else 'cpu_command'
                write(status_path, status)
                print(json.dumps({'event': 'start', **record}), flush=True)

            try:
                with logfile.open('x') as handle:
                    code = run_foreground(record['command'], handle, environment, record_pid)
                if code == 0 and plan['mode'] == 'prepare':
                    verify_prepared_data(root, config, plan['scenes'])
            except Exception as error:
                record['error'] = str(error)
                code = 1
            record.update(returncode=code, seconds=time.perf_counter() - started,
                status='complete' if code == 0 else 'failed', finished_at=datetime.now(timezone.utc).isoformat())
            write(status_path, status)
            print(json.dumps({'event': 'finish', **record}), flush=True)
            if code:
                status['status'] = 'failed'
                write(status_path, status)
                return code
        status.update(status='complete', finished_at=datetime.now(timezone.utc).isoformat())
        write(status_path, status)
        return 0
    finally:
        os.chdir(previous_directory)


def main(argv=None):
    args = parse_args(argv)
    config, meta = load_config(args.config)
    plan = build_plan(args, config, meta, python_executable='python' if args.dry_run else sys.executable)
    if args.dry_run:
        print(json.dumps({'dry_run': True, **plan}, indent=2))
        return 0
    if LOCAL_ROOT.resolve() != ROOT.resolve():
        raise RuntimeError('Execution is restricted to the new server project; use --dry-run locally')
    return execute_plan(plan, config)


if __name__ == '__main__':
    raise SystemExit(main())
