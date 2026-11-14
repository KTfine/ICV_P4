#!/usr/bin/env python3
"""Verify the pinned P1 model files and metric weights and prepare an offline metric cache.

Run without --download after copying the files named in part1-assets-lock.json.
Optional downloading respects the upstream Omega access gate via HF_TOKEN.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify(path, item):
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError('Weights must be independent files: ' + str(path))
    if path.stat().st_size != item['size_bytes'] or sha256(path) != item['sha256']:
        raise ValueError('Weight does not match the pinned SHA-256: ' + str(path))


def prepare(root, download=False):
    root = root.resolve()
    lock = json.loads((root/'configs/part1-assets-lock.json').read_text())
    records = []
    for item in lock['assets']:
        target = root/item['path']
        if not target.resolve().is_relative_to(root):
            raise ValueError('Asset path escapes project')
        if not target.exists():
            if not download:
                raise FileNotFoundError(f"Place the pinned weight at {target}, or use --download")
            if shutil.disk_usage(root).free < item['size_bytes'] * 2 + 1024**3:
                raise RuntimeError('Insufficient free disk space for download plus independent copy')
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix+'.partial')
            if item['repo'].startswith(('facebook/', 'depth-anything/')):
                from huggingface_hub import hf_hub_download
                source = hf_hub_download(item['repo'], item['file'], revision=item['revision'],
                    cache_dir=str(root/'cache/huggingface/hub'), token=os.environ.get('HF_TOKEN'))
                shutil.copyfile(source, partial)
            else:
                with urllib.request.urlopen(item['url'], timeout=60) as response, partial.open('wb') as stream:
                    shutil.copyfileobj(response, stream, length=4*1024*1024)
            verify(partial, item)
            partial.replace(target)
        verify(target, item)
        records.append({**item, 'server_path': str(target), 'verified': True})
        print('Verified ' + item['file'], flush=True)
    vgg = next(item for item in records if item['file'] == 'vgg16-397923af.pth')
    cached = root/'cache/torch/hub/checkpoints'/vgg['file']
    cached.parent.mkdir(parents=True, exist_ok=True)
    if not cached.exists() or sha256(cached) != vgg['sha256']:
        partial = cached.with_suffix('.partial')
        shutil.copyfile(vgg['server_path'], partial)
        verify(partial, vgg)
        partial.replace(cached)
    verify(cached, vgg)
    manifest = {'schema_version': 2, 'status': 'verified',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'assets': records}
    destination = root/'configs/reusable-assets.json'
    partial = destination.with_suffix('.partial')
    partial.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    partial.replace(destination)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    prepare(args.root, args.download)
