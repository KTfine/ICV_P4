#!/usr/bin/env python3
"""Serial, guarded Part 1 runtime supplementation; CPU coordinator only.

Every initializer, trainer and evaluator remains a foreground child of the
unchanged GPU guard. No polling/retry on resource refusal. --resume is explicit
and only skips completed jobs whose recorded inputs and outputs still match.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import time

LOCAL_ROOT = Path(__file__).resolve().parents[1]
SERVER_ROOT = Path(__file__).resolve().parents[1]
SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841', 'mip360-counter', 'mip360-stump')
METHODS = ('colmap', 'vggt', 'omega', 'da3')
DEFAULT_CONFIG = 'configs/part1-runtime-v1.json'
SHARED_FILES = (
    'scripts/activate.sh', 'scripts/run_gpu.sh', 'scripts/gpu_guard.py',
    'scripts/p1_runtime_batch.py', 'scripts/p1_runtime_launch.py', 'scripts/p1_runtime_clock.py',
    'scripts/p1_runtime_initialize.py', 'scripts/p1_runtime_train.py',
    'scripts/p1_initialize.py', 'scripts/p1_da3_initialize.py',
    'scripts/p1_train.py', 'scripts/p1_train_support.py', 'scripts/p1_evaluate.py',
    'scripts/p1_colmap_io.py', 'scripts/p1_geometry.py', 'scripts/p1_split.py',
    'configs/reusable-assets.json', 'configs/part1-source-lock.json',
    'configs/part1-da3-source-assets.json',
)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def relative(value):
    if not isinstance(value, str) or not value or ':' in value or '\\' in value:
        raise ValueError(f'Expected a project-relative POSIX path: {value!r}')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or str(path) != value:
        raise ValueError(f'Unsafe relative path: {value}')
    return value


def checked(root, value, *, exists=True):
    path = (Path(root) / relative(value)).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError('Path escaped the new project')
    if exists and not path.exists():
        raise FileNotFoundError(path)
    return path


def validate_config(config):
    for key, value in {'schema_version': 1, 'methods': list(METHODS),
                       'initializer_repetitions': 3, 'training_repetitions': 1,
                       'training_initialization_repeat': 0, 'seed': 42,
                       'iterations': 30000, 'max_points': 100000,
                       'confidence_drop': 0.2}.items():
        if config.get(key) != value:
            raise ValueError(f'Runtime protocol drift: {key}')
    identifier = config['experiment_id']
    if not re.fullmatch(r'part1-runtime-v[1-9][0-9]*(?:-[a-z0-9]+)*', identifier):
        raise ValueError('Use a separate versioned runtime experiment namespace')
    if config['initialization_root'] != 'initialization/' + identifier or config['model_root'] != 'outputs/' + identifier:
        raise ValueError('Runtime outputs must stay in their separate namespace')
    if [s['scene'] for s in config['scenes']] != list(SCENES):
        raise ValueError('Expected the five frozen Part 1 scenes in order')
    if config['resources'] != {'max_concurrent_gpu_jobs': 2, 'gpu': 'explicit_per_worker', 'cpu_threads': 4, 'minimum_free_gib': 20}:
        raise ValueError('Runtime batch allows two disjoint workers, one guarded GPU per job and four CPU threads')
    for scene in config['scenes']:
        for path in [scene['manifest'], scene['expected_protocol'], *scene['baseline_protocols'].values()]:
            relative(path)
        if set(scene['baseline_protocols']) != set(METHODS):
            raise ValueError('Each scene needs all four original baseline protocols')
        mip = scene['scene'].startswith('mip360-')
        if scene['colmap_matching'] != ('exhaustive' if mip else 'sequential'):
            raise ValueError('COLMAP matching differs from frozen scene settings')
        if scene['loop_endpoints'] != (10 if scene['scene'] == 'dl3dv-2' else 0):
            raise ValueError('COLMAP endpoint matching differs from frozen settings')
        if scene['da3_ref_view_strategy'] != ('saddle_balanced' if mip else 'middle'):
            raise ValueError('DA3 reference strategy differs from frozen settings')
    return config


def load_config(root, name=DEFAULT_CONFIG):
    path = checked(root, name)
    return validate_config(read(path)), {'path': relative(name), 'sha256': digest(path)}


def build_plan(config, meta, run_id, python='python', *, shard_index=0, shard_count=1, gpu='auto'):
    validate_config(config)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id) or run_id in ('.', '..'):
        raise ValueError('Use a simple run ID, not a path')
    if shard_count not in (1, 2) or not 0 <= shard_index < shard_count:
        raise ValueError('Use one or two disjoint shards with a valid shard index')
    if gpu != 'auto' and not re.fullmatch(r'[0-9]+', gpu):
        raise ValueError('GPU must be auto or a physical nonnegative index')
    if shard_count == 2 and gpu == 'auto':
        raise ValueError('Parallel workers require explicit different GPU indices')
    jobs, pair_indices = [], []
    batch_dir = config['model_root'] + '/batch/' + run_id + f'/shard_{shard_index:02d}_of_{shard_count:02d}'

    def add(stage, scene, method, repeat, arguments, output):
        identifier = f"{scene['scene']}-{method}-{stage}-{repeat:02d}"
        child = [python, '-u', *arguments]
        guard_log = f'{batch_dir}/{identifier}.guard.jsonl'
        jobs.append({'id': identifier, 'stage': stage, 'scene': scene['scene'],
            'method': method, 'repeat': repeat, 'manifest': scene['manifest'],
            'baseline_protocol': scene['baseline_protocols'][method], 'output': output,
            'child_command': child, 'command': ['bash', '--noprofile', '--norc',
                'scripts/run_gpu.sh', '--gpu', gpu, '--log', guard_log, '--', *child],
            'guard_log': guard_log, 'log': f'{batch_dir}/{identifier}.log'})

    for scene_index, scene in enumerate(config['scenes']):
        for method_index, method in enumerate(METHODS):
            pair_index = scene_index * len(METHODS) + method_index
            if pair_index % shard_count != shard_index:
                continue
            pair_indices.append(pair_index)
            for repeat in range(config['initializer_repetitions']):
                output = f"{config['initialization_root']}/{scene['scene']}/{method}/repeat_{repeat:02d}"
                command = ['scripts/p1_runtime_initialize.py', '--scene', scene['manifest'],
                    '--method', method, '--output', output, '--seed', '42',
                    '--max-points', '100000', '--confidence-drop', '0.2']
                if method == 'colmap':
                    command += ['--colmap-matching', scene['colmap_matching']]
                    if scene['colmap_matching'] == 'sequential':
                        command += ['--overlap', '10', '--quadratic-overlap', '--loop-endpoints', str(scene['loop_endpoints'])]
                if method == 'da3':
                    command += ['--da3-ref-view-strategy', scene['da3_ref_view_strategy']]
                add('initialize', scene, method, repeat, command, output)
            initialization = f"{config['initialization_root']}/{scene['scene']}/{method}/repeat_00"
            output = f"{config['model_root']}/{scene['scene']}/{method}/repeat_00"
            add('train', scene, method, 0, ['scripts/p1_runtime_train.py',
                '--manifest', scene['manifest'], '--initialization', initialization, '--output', output,
                '--expected-protocol', scene['expected_protocol'],
                '--baseline-protocol', scene['baseline_protocols'][method],
                '--iterations', '30000', '--seed', '42'], output)
            add('evaluate', scene, method, 0, ['scripts/p1_evaluate.py',
                '--manifest', scene['manifest'], '--initialization', initialization, '--model', output,
                '--iteration', '30000', '--split', 'test'], output + '/evaluation/test_30000')
    assert len(jobs) == 100 // shard_count
    return {'schema_version': 1, 'run_id': run_id, 'config': meta, 'batch_dir': batch_dir,
            'shard_index': shard_index, 'shard_count': shard_count, 'pair_indices': pair_indices,
            'gpu': gpu, 'max_concurrent_gpu_jobs': config['resources']['max_concurrent_gpu_jobs'],
            'measurement_scope': 'Three independent-process initialization timings; one fresh full 30k training using repeat_00, then final test. Test timing is excluded from reconstruction runtime.',
            'jobs': jobs}


def freeze_inputs(root, config, meta):
    names = set(SHARED_FILES) | {meta['path']}
    for scene in config['scenes']:
        names.update([scene['manifest'], scene['expected_protocol'], *scene['baseline_protocols'].values()])
        manifest = read(checked(root, scene['manifest']))
        counts = {split: sum(f['split'] == split for f in manifest['frames']) for split in ('train', 'val', 'test')}
        if counts != scene['counts']:
            raise ValueError('Manifest split counts changed: ' + scene['scene'])
        if manifest['scene'] != scene['scene']:
            raise ValueError('Manifest scene mismatch')
        for frame in manifest['frames']:
            if frame['split'] not in ('train', 'val', 'test'):
                continue
            source = Path(frame['image_path'])
            image = source.resolve() if source.is_absolute() else checked(root, frame['image_path'])
            if Path(root).resolve() not in image.parents:
                raise ValueError('Manifest image escaped the new project')
            if not image.is_file():
                raise ValueError('Expected an image file: ' + str(image))
        for baseline_name in scene['baseline_protocols'].values():
            baseline = read(checked(root, baseline_name))
            if baseline['manifest_sha256'] != digest(checked(root, scene['manifest'])):
                raise ValueError('Original formal manifest hash differs: ' + baseline_name)
    snapshot = {name: digest(checked(root, name)) for name in sorted(names)}
    if snapshot[meta['path']] != meta['sha256']:
        raise ValueError('Configuration changed during preflight')
    return snapshot


def verify_frozen(root, snapshot):
    for name, expected in snapshot.items():
        if digest(checked(root, name)) != expected:
            raise ValueError('Frozen source/input changed: ' + name)


def require_seconds(record, keys):
    for key in keys:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('Missing/invalid runtime field: ' + key)


def validate_result(root, job):
    output = checked(root, job['output'])
    manifest_path = checked(root, job['manifest'])
    manifest = read(manifest_path)
    stage = job['stage']
    artifacts = []
    if stage == 'initialize':
        status, runtime = read(output / 'status.json'), read(output / 'runtime.json')
        cameras = read(output / 'cameras.json')['cameras']
        if status['status'] != 'complete' or runtime['status'] != 'complete':
            raise ValueError('Initializer did not complete successfully')
        expected = [f['name'] for f in manifest['frames'] if f['split'] == 'train']
        if [c['name'] for c in cameras] != expected or status['num_registered_images'] != len(expected):
            raise ValueError('Initializer train-camera coverage/order differs')
        if status['input_manifest_sha256'] != digest(manifest_path) or status['method'] != job['method']:
            raise ValueError('Initializer input/method mismatch')
        require_seconds(runtime, ['init_seconds'])
        artifacts = [output / p for p in ('status.json', 'runtime.json', 'cameras.json', 'points.ply')]
    elif stage == 'train':
        status, runtime = read(output / 'training_status.json'), read(output / 'runtime.json')
        protocol = read(output / 'training_protocol.json')
        if status['status'] != 'complete' or status['iteration'] != 30000 or runtime['status'] != 'complete':
            raise ValueError('Training did not complete at 30k')
        require_seconds(runtime, ['gs_seconds', 'final_save_seconds'])
        baseline = read(checked(root, job['baseline_protocol']))
        for key in ('optimization', 'pipeline', 'seed', 'camera_optimization', 'exposure_optimization'):
            if protocol[key] != baseline[key]:
                raise ValueError('Full training recipe differs: ' + key)
        if protocol['manifest_sha256'] != digest(manifest_path) or protocol.get('checkpoint') is not None:
            raise ValueError('Fresh training input mismatch')
        initialization_arg = job['child_command'][job['child_command'].index('--initialization') + 1]
        initialization = checked(root, initialization_arg)
        for field, file in [('cameras_sha256', 'cameras.json'), ('points_sha256', 'points.ply')]:
            if protocol[field] != digest(initialization / file):
                raise ValueError('Training initialization changed: ' + file)
        artifacts = [output / p for p in ('training_status.json', 'runtime.json', 'training_protocol.json',
            'point_cloud/iteration_30000/point_cloud.ply', 'point_cloud/iteration_30000/metadata.json')]
    else:
        metrics = read(output / 'metrics.json')
        names = [f['name'] for f in manifest['frames'] if f['split'] == 'test']
        if (metrics['split'] != 'test' or metrics['iteration'] != 30000 or
                metrics['scene'] != job['scene'] or metrics['method'] != job['method'] or
                metrics['view_count'] != len(names) or [v['name'] for v in metrics['per_view']] != names):
            raise ValueError('Final fixed test coverage mismatch')
        for key in ('psnr', 'ssim', 'lpips_vgg'):
            values = [v[key] for v in metrics['per_view']]
            if not all(math.isfinite(x) for x in values) or not math.isclose(metrics[key], sum(values) / len(values), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError('Test metric mean mismatch: ' + key)
        artifacts = [output / 'metrics.json']
    for artifact in artifacts:
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise ValueError('Missing/empty completed artifact: ' + str(artifact))
    return {path.relative_to(root).as_posix(): digest(path) for path in artifacts}


def check_output_absent(root, job):
    output = checked(root, job['output'], exists=False)
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing stage output: ' + str(output))


@contextmanager
def coordinator_lock(path):
    if os.name != 'posix':
        raise RuntimeError('Execution requires the Linux server')
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another runtime coordinator owns the batch lock') from error
        handle.seek(0); handle.truncate(); handle.write(str(os.getpid()) + '\n'); handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_foreground(command, handle, root, environment, on_start):
    child, interrupted = None, []

    def forward(signum, _frame=None):
        interrupted.append(signum)
        if child is not None and child.poll() is None:
            # Only this coordinator's guard/session; never an unrelated process.
            os.killpg(child.pid, signum)

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, forward)
    try:
        child = subprocess.Popen(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=environment, start_new_session=True)
        on_start(child.pid)
        if interrupted:
            forward(interrupted[-1])
        code = child.wait()
        return 128 + interrupted[-1] if interrupted else code
    finally:
        if child is not None and child.poll() is None:
            forward(signal.SIGTERM)
            # The unchanged guard forwards interruption and reaps its own child.
            child.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def guard_launched(path):
    if not path.exists():
        return False
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return any(event.get('event') == 'launch' for event in events)


def validate_execution_environment(root):
    if root != SERVER_ROOT.resolve() or os.name != 'posix':
        raise RuntimeError('Actual execution is restricted to the new Linux server project')
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise RuntimeError('Run this CPU coordinator outside a GPU guard with CUDA_VISIBLE_DEVICES=')
    if Path(os.environ.get('P4_ROOT', '')).resolve() != root:
        raise RuntimeError('Source scripts/activate.sh before running the coordinator')


def execute(plan, config, root, *, resume=False, max_jobs=None):
    root = Path(root).resolve()
    validate_execution_environment(root)
    batch_dir = checked(root, plan['batch_dir'], exists=False)
    status_path = batch_dir / 'status.json'
    # Pair-level locks are independent of run-id and shard-count. Thus a second
    # run of the same shard, or a single-worker run overlapping either half,
    # cannot overwrite/work on the same scene/method outputs.
    with ExitStack() as locks:
        for pair_index in plan['pair_indices']:
            lock = checked(root, config['model_root'] + f'/.runtime-pair-{pair_index:02d}.lock', exists=False)
            locks.enter_context(coordinator_lock(lock))
        frozen = freeze_inputs(root, config, plan['config'])
        if resume:
            state = read(status_path)
            if state['plan'] != plan or state['frozen_sha256'] != frozen:
                raise ValueError('Resume plan/source/input snapshot differs; preserve this batch and investigate')
            if state['status'] not in ('ready_for_review', 'blocked_resource', 'complete'):
                raise ValueError('Resume only a reviewed boundary or resource refusal; a failed/interrupted job requires investigation')
        else:
            batch_dir.mkdir(parents=True, exist_ok=False)
            state = {'schema_version': 1, 'plan': plan, 'config_snapshot': config,
                'frozen_sha256': frozen, 'status': 'preflight', 'created_at': utcnow(),
                'jobs': {job['id']: {'status': 'pending', 'attempts': []} for job in plan['jobs']}}
        state.update(pid=os.getpid(), status='running', resumed_at=utcnow() if resume else None)
        write(status_path, state)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            environment[name] = '4'
        performed = 0
        for job in plan['jobs']:
            record = state['jobs'][job['id']]
            if record['status'] == 'complete':
                if validate_result(root, job) != record['artifact_sha256']:
                    raise ValueError('Completed outputs changed: ' + job['id'])
                continue
            if max_jobs is not None and performed >= max_jobs:
                state.update(status='ready_for_review', current_job=None, finished_at=utcnow())
                write(status_path, state)
                return 0
            verify_frozen(root, frozen)
            free_bytes = shutil.disk_usage(root).free
            if free_bytes < config['resources']['minimum_free_gib'] * 1024 ** 3:
                state.update(status='blocked_resource', resource_reason='insufficient_free_disk', free_bytes=free_bytes, current_job=job['id'])
                write(status_path, state)
                return 3
            check_output_absent(root, job)
            attempt_number = len(record['attempts'])
            logfile = checked(root, job['log'] + (f'.attempt{attempt_number:02d}' if attempt_number else ''), exists=False)
            guardfile = checked(root, job['guard_log'] + (f'.attempt{attempt_number:02d}' if attempt_number else ''), exists=False)
            command = list(job['command'])
            command[command.index('--log') + 1] = guardfile.relative_to(root).as_posix()
            attempt = {'started_at': utcnow(), 'status': 'running', 'command': command,
                'log': logfile.relative_to(root).as_posix(), 'guard_log': guardfile.relative_to(root).as_posix()}
            record['attempts'].append(attempt)
            record['status'] = 'running'; state['current_job'] = job['id']
            write(status_path, state)
            started = time.perf_counter()

            def on_start(pid):
                attempt['guard_pid'] = pid
                write(status_path, state)
                print(json.dumps({'event': 'stage_start', 'job': job['id'], 'guard_pid': pid}), flush=True)

            try:
                with logfile.open('x', encoding='utf-8') as handle:
                    code = run_foreground(command, handle, root, environment, on_start)
                if code == 0:
                    record['artifact_sha256'] = validate_result(root, job)
            except Exception as error:
                attempt['error'] = repr(error); code = 1
            attempt.update(returncode=code, finished_at=utcnow(), supervisor_wall_seconds=time.perf_counter() - started)
            if code:
                refused = code in (2, 3) and not guard_launched(guardfile) and not checked(root, job['output'], exists=False).exists()
                attempt['status'] = 'resource_refused' if refused else 'failed'
                record['status'] = 'pending' if refused else 'failed'
                state.update(status='blocked_resource' if refused else 'failed', finished_at=utcnow())
                write(status_path, state)
                print(json.dumps({'event': 'batch_stopped', 'job': job['id'], 'status': state['status'], 'returncode': code}), flush=True)
                return code
            attempt['status'] = record['status'] = 'complete'
            performed += 1
            write(status_path, state)
            print(json.dumps({'event': 'stage_complete', 'job': job['id']}), flush=True)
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
    parser.add_argument('--max-jobs', type=int, help='Stop at a successful stage boundary after this many newly completed jobs')
    parser.add_argument('--shard-count', type=int, choices=(1, 2), default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--gpu', default='auto')
    args = parser.parse_args(argv)
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error('--max-jobs must be positive')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.root.resolve()
    config, meta = load_config(root, args.config)
    plan = build_plan(config, meta, args.run_id, python='python' if args.dry_run else sys.executable,
                      shard_index=args.shard_index, shard_count=args.shard_count, gpu=args.gpu)
    if args.dry_run:
        print(json.dumps({'dry_run': True, **plan}, indent=2))
        return 0
    return execute(plan, config, root, resume=args.resume, max_jobs=args.max_jobs)


if __name__ == '__main__':
    raise SystemExit(main())
