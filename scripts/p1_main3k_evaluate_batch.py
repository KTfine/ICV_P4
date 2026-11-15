#!/usr/bin/env python3
"""Evaluate the saved 3k states of the same twelve completed 15k runs.

CPU coordinator; each GPU evaluation is a foreground child of run_gpu.sh.
Existing complete evaluations are checked and reused; partial output is refused.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from p1_runtime_batch import (checked, coordinator_lock, digest, read,
    run_foreground, utcnow, validate_execution_environment, verify_frozen, write)

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841')
METHODS = ('colmap', 'vggt', 'omega', 'da3')
SOURCES = ('scripts/p1_main3k_evaluate_batch.py', 'scripts/p1_runtime_batch.py',
    'scripts/p1_evaluate.py', 'scripts/p1_train_support.py', 'scripts/p1_colmap_io.py',
    'scripts/p1_geometry.py', 'scripts/p1_split.py', 'scripts/run_gpu.sh',
    'scripts/gpu_guard.py', 'scripts/activate.sh', 'configs/part1-main3k-v1.json')


def plan(config, shard, shards):
    if config['iterations'] != 3000 or config['source_iterations'] != 15000:
        raise ValueError('This study compares the saved3k states of the completed15k runs')
    if config['model_root'] != 'outputs/part1-runtime15-v1' or config['initialization_root'] != 'initialization/part1-runtime15-v1':
        raise ValueError('Main comparison must use a single matched source batch')
    if tuple(config['methods']) != METHODS or tuple(s['scene'] for s in config['scenes']) != SCENES:
        raise ValueError('Unexpected scene/method scope')
    if shards not in (1, 2) or not 0 <= shard < shards:
        raise ValueError('Expected one or two disjoint shards')
    jobs = []
    for i, scene in enumerate(config['scenes']):
        for j, method in enumerate(METHODS):
            index = i * 4 + j
            if index % shards != shard:
                continue
            jobs.append({'pair_index': index, 'scene': scene['scene'], 'method': method,
                'manifest': scene['manifest'],
                'initialization': f"{config['initialization_root']}/{scene['scene']}/{method}/repeat_00",
                'model': f"{config['model_root']}/{scene['scene']}/{method}/repeat_00"})
    return jobs


def check_metrics(metrics, frames, scene, method):
    names = [f['name'] for f in frames if f['split'] == 'test']
    if (metrics.get('iteration') != 3000 or metrics.get('split') != 'test' or
            metrics.get('scene') != scene or metrics.get('method') != method or
            metrics.get('view_count') != len(names) or
            [v['name'] for v in metrics['per_view']] != names):
        raise ValueError('Fixed3k test identity/coverage differs')
    for key in ('psnr', 'ssim', 'lpips_vgg'):
        values = [v[key] for v in metrics['per_view']]
        if not values or not all(math.isfinite(v) for v in values) or not math.isclose(
                metrics[key], sum(values) / len(values), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError('Invalid test mean: ' + key)
    return names


def validate_output(root, job):
    model = checked(root, job['model'])
    output = model / 'evaluation/test_3000'
    names = check_metrics(read(output / 'metrics.json'), read(checked(root, job['manifest']))['frames'],
                          job['scene'], job['method'])
    files = [output / 'metrics.json', output / 'comparison.png']
    files += [output / (Path(name).stem + '_render.png') for name in names]
    if not all(p.is_file() and p.stat().st_size > 0 for p in files):
        raise ValueError('Missing test render artifacts')
    return {p.relative_to(root).as_posix(): digest(p) for p in files}


def validate_inputs(root, job):
    model = checked(root, job['model']); init = checked(root, job['initialization'])
    manifest = checked(root, job['manifest']); protocol = read(model / 'training_protocol.json')
    status = read(model / 'training_status.json')
    if status.get('status') != 'complete' or status.get('iteration') != 15000:
        raise ValueError('Source training must be complete15k')
    if protocol['optimization']['iterations'] != 15000 or protocol.get('initialization_context') is not None:
        raise ValueError('Main run must be a default fixed15k source')
    for field, path in (('manifest_sha256', manifest), ('cameras_sha256', init/'cameras.json'),
                        ('points_sha256', init/'points.ply')):
        if protocol[field] != digest(path):
            raise ValueError('Source initialization changed: ' + field)
    node = model / 'point_cloud/iteration_3000'
    if read(node / 'metadata.json')['iteration'] != 3000 or not (node/'point_cloud.ply').stat().st_size:
        raise ValueError('Missing fixed3k checkpoint')
    timing = read(model / 'checkpoint_runtime.json')['3000']
    if timing['iteration'] != 3000 or any(timing[k] < 0 for k in ('gs_seconds_at_save','model_save_seconds')):
        raise ValueError('Missing fixed3k clock')
    inputs = [manifest, init/'cameras.json', init/'points.ply', model/'training_protocol.json',
              model/'checkpoint_runtime.json', node/'metadata.json', node/'point_cloud.ply']
    return {p.relative_to(root).as_posix(): digest(p) for p in inputs}


def execute(args):
    root = ROOT.resolve(); validate_execution_environment(root)
    config = read(root/'configs/part1-main3k-v1.json')
    jobs = plan(config, args.shard_index, args.shard_count)
    folder = root / f'outputs/part1-main3k-v1/batch/{args.run_id}/shard_{args.shard_index:02d}'
    with ExitStack() as locks:
        for job in jobs:
            locks.enter_context(coordinator_lock(root/f"outputs/part1-main3k-v1/.pair-{job['pair_index']:02d}.lock"))
        if folder.exists():
            raise FileExistsError('Run state already exists; inspect its PID and logs before any new operation')
        frozen = {name: digest(checked(root, name)) for name in SOURCES}
        for job in jobs:
            frozen.update(validate_inputs(root, job))
        folder.mkdir(parents=True)
        state = {'run_id':args.run_id, 'status':'running', 'pid':os.getpid(), 'gpu':args.gpu,
                 'started_at':utcnow(), 'frozen_sha256':frozen, 'jobs':[]}
        state_path = folder/'status.json'; write(state_path, state)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env[key] = '4'
        try:
            for job in jobs:
                verify_frozen(root, frozen)
                output = root/job['model']/'evaluation/test_3000'
                item = {**job, 'status':'pending'}; state['jobs'].append(item)
                if output.exists():
                    item.update(status='reused_complete', artifacts=validate_output(root, job))
                    write(state_path, state); continue
                log = folder/f"{job['scene']}-{job['method']}.log"
                guard = log.with_suffix('.guard.jsonl')
                command = ['bash','--noprofile','--norc','scripts/run_gpu.sh','--gpu',args.gpu,
                    '--log',str(guard.relative_to(root)),'--',sys.executable,'-u','scripts/p1_evaluate.py',
                    '--manifest',job['manifest'],'--initialization',job['initialization'],
                    '--model',job['model'],'--iteration','3000','--split','test','--cpu-threads','4']
                item.update(status='running', command=command, started_at=utcnow(), log=str(log.relative_to(root)))
                write(state_path, state)
                def on_start(pid):
                    item['guard_pid'] = pid; write(state_path, state)
                with log.open('x') as handle:
                    code = run_foreground(command, handle, root, env, on_start)
                item.update(returncode=code, finished_at=utcnow())
                if code:
                    item['status']='stopped_on_error'; state['status']='stopped_on_error'; write(state_path,state)
                    return code
                item.update(status='complete', artifacts=validate_output(root, job))
                verify_frozen(root, frozen); write(state_path,state)
                time.sleep(5)
            state.update(status='complete', finished_at=utcnow()); write(state_path,state)
            return 0
        except BaseException as error:
            state.update(status='failed', error=repr(error), finished_at=utcnow()); write(state_path,state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--shard-count',type=int,choices=(1,2),default=1)
    parser.add_argument('--shard-index',type=int,choices=(0,1),default=0)
    parser.add_argument('--gpu',default='auto')
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',args.run_id):
        parser.error('Run ID must be a simple name')
    if args.gpu != 'auto' and not re.fullmatch(r'\d+',args.gpu):
        parser.error('GPU must be auto or an explicit index')
    if args.shard_count == 2 and args.gpu == 'auto':
        parser.error('Two workers need explicitly disjoint GPUs')
    jobs = plan(read(ROOT/'configs/part1-main3k-v1.json'),args.shard_index,args.shard_count)
    if args.dry_run:
        print(json.dumps(jobs,indent=2)); return 0
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
