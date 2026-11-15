#!/usr/bin/env python3
"""Detach whole CPU coordinators, each retaining foreground guarded GPU children."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', default='configs/part1-budget15-v1.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-pairs', type=int)
    parser.add_argument('--shards', nargs='+', type=int, choices=(0, 1), default=[0, 1])
    args = parser.parse_args()
    if os.name != 'posix' or Path(os.environ.get('P4_ROOT', '')).resolve() != ROOT:
        raise RuntimeError('Source the new-project activate.sh on the Linux server')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Launch this CPU coordinator with CUDA_VISIBLE_DEVICES=')
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error('--max-pairs must be positive')
    if len(args.shards) != len(set(args.shards)):
        raise ValueError('Duplicate shards')
    # Reuse all run-id/config/path validation before detaching anything.
    from p1_budget15_batch import load_config, build_plan
    config, meta = load_config(ROOT, args.config)
    log_dir = ROOT / 'logs/part1-runtime15-v1'
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    records = []
    for shard in args.shards:
        build_plan(config, meta, args.run_id, shard_count=2, shard_index=shard, gpu=str(shard))
        for old in log_dir.glob('launch-*.json'):
            record = json.loads(old.read_text())
            for worker in record.get('workers', []):
                if worker['shard_index'] != shard:
                    continue
                cmdline = Path('/proc') / str(worker['pid']) / 'cmdline'
                if cmdline.exists() and b'p1_budget15_batch.py' in cmdline.read_bytes():
                    raise RuntimeError(f"Runtime coordinator already active for shard {shard}: PID {worker['pid']}")
        command = [sys.executable, '-u', 'scripts/p1_budget15_batch.py', '--config', args.config,
                   '--run-id', args.run_id, '--shard-count', '2', '--shard-index', str(shard), '--gpu', str(shard)]
        if args.resume:
            command.append('--resume')
        if args.max_pairs is not None:
            command += ['--max-pairs', str(args.max_pairs)]
        log = log_dir / f'{args.run_id}-shard{shard}-{stamp}.log'
        with log.open('xb') as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        records.append({'shard_index': shard, 'gpu_index': shard, 'pid': process.pid,
                        'command': command, 'log': str(log.relative_to(ROOT))})
        # Write each PID immediately so interruption never loses a launched worker.
        record_path = log_dir / f'launch-{stamp}.json'
        record_path.write_text(json.dumps({'run_id': args.run_id, 'started_utc': stamp,
            'resume': args.resume, 'max_pairs': args.max_pairs, 'workers': records}, indent=2) + '\n')
    time.sleep(1)
    print(json.dumps({'launcher_record': str(record_path.relative_to(ROOT)), 'workers': records}, indent=2))


if __name__ == '__main__':
    main()
