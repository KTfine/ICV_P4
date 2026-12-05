"""Restore and evaluate the published 12 fixed-3k checkpoints without training."""
from Part1.Tools.configs.paths import PART1_RUNTIME, run_directory, part1_directory
from pathlib import Path
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
import csv

from Part1.Tools.configs.settings import PROJECT, COURSE_SCENES as SCENES, METHODS, MANIFESTS
from Part1.Tools.records.storage import digest, read_json, write_json, merge_csv

TAG = 'part1-main3k-checkpoints-v1'
ASSETS = PART1_RUNTIME
BUNDLES = PART1_RUNTIME / 'releases' / TAG
RESULT = run_directory('Part1', 'release_3k')
OUTPUT = PROJECT / 'Part1/Output/Images'
ASSET_SPEC = PROJECT / 'Part1/Tools/configs/assets.py'


def historical_scores():
    """The retained verification CSV supplies the original release comparison."""
    with (PROJECT/'Part1/Result/checkpoint_verification.csv').open() as stream:
        return {(r['dataset'],r['method']):r for r in csv.DictReader(stream)}


def verify_bundle(scene):
    manifest = read_json(part1_directory(scene, METHODS[0]) / 'scene.json')
    from Part1.Tools.models.support import relocate_image_paths
    relocated = relocate_image_paths(manifest, MANIFESTS[scene])
    expected_rows = historical_scores()
    for method in METHODS:
        model = part1_directory(scene, method)
        protocol = read_json(model / 'training_protocol.json')
        metadata = read_json(model / 'metadata.json')
        if protocol['manifest_sha256'] != digest(model / 'scene.json'):
            raise ValueError('Released manifest does not match the training protocol')
        if protocol['cameras_sha256'] != digest(model / 'cameras.json'):
            raise ValueError('Released cameras do not match the training protocol')
        if metadata['iteration'] != 3000 or metadata['active_sh_degree'] != 3 or protocol['seed'] != 42:
            raise ValueError('Unexpected checkpoint iteration, SH degree or seed')
        if protocol['test_rgb_used_for_training'] or protocol['camera_optimization'] or protocol['exposure_optimization']:
            raise ValueError('The released experiment does not match the fixed-camera protocol')
        ply = model / 'point_cloud.ply'
        if digest(ply) != expected_rows[scene, method]['checkpoint_sha256']:
            raise ValueError('Retained checkpoint differs from the verified release.')
        with ply.open('rb') as stream:
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError('Incomplete PLY header')
                if line.startswith(b'element vertex '):
                    count = int(line.split()[-1])
                    if count != int(expected_rows[scene, method]['gaussian_count']):
                        raise ValueError('Checkpoint Gaussian count differs from the reported cohort')
                if line.strip() == b'end_header':
                    break
    return relocated


def restore(*, dry_run=False):
    from Part1.Tools.configs.assets import release_spec
    lock = release_spec()
    if dry_run:
        return {'writes': False, 'training_started': False, 'release': lock['url'],
                'download_bytes': sum(a['size'] for a in lock['assets']), 'models': 12}
    if all((part1_directory(scene, method) / name).is_file()
           for scene in SCENES for method in METHODS
           for name in ('point_cloud.ply', 'metadata.json', 'cameras.json', 'training_protocol.json', 'scene.json')):
        for scene in SCENES:
            verify_bundle(scene)
        return {'models': 12, 'training_started': False, 'reused_retained_models': True}
    downloads = BUNDLES / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    for asset in lock['assets']:
        path = downloads / asset['name']
        if not path.exists():
            environment = {k: v for k, v in os.environ.items() if not k.lower().endswith('_proxy')}
            subprocess.run(['gh', 'release', 'download', TAG, '--repo', lock['repository'],
                            '--dir', str(downloads), '--pattern', asset['name']], env=environment, check=True)
        if path.stat().st_size != asset['size'] or 'sha256:' + digest(path) != asset['digest']:
            raise ValueError(f'Download checksum differs from the published asset: {path.name}')
        if path.suffix != '.zip':
            continue
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                parts = Path(item.filename).parts
                if parts[:2] != ('checkpoints', 'main3k'):
                    raise ValueError('Unexpected release archive layout')
                target = BUNDLES / 'checkpoints' / Path(*parts[2:])
                if not target.resolve().is_relative_to((BUNDLES / 'checkpoints').resolve()):
                    raise ValueError('Archive path escapes its destination')
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as source, target.open('wb') as destination:
                        shutil.copyfileobj(source, destination)
    scenes = {}
    for scene in SCENES:
        bundle = BUNDLES / 'checkpoints' / scene
        for line in (bundle / 'models.sha256').read_text().splitlines():
            expected, relative = line.split(maxsplit=1)
            path = bundle / relative
            if not path.resolve().is_relative_to(bundle.resolve()) or digest(path) != expected:
                raise ValueError(f'Release artifact changed: {scene}/{relative}')
        from Part1.Tools.records.checkpoints import retain_part1
        for method in METHODS:
            retain_part1(scene, method, bundle / method,
                         bundle / method / 'initialization', bundle / 'scene.json')
        relocated = verify_bundle(scene)
        scenes[scene] = {'test_views': sum(f['split'] == 'test' for f in relocated['frames']),
                        'canonical_manifest_sha256': digest(MANIFESTS[scene]),
                        'released_manifest_sha256': digest(part1_directory(scene, METHODS[0]) / 'scene.json')}
    result = {'release': lock['url'], 'assets': lock['assets'], 'models': 12, 'scenes': scenes,
              'image_relocation': 'Image paths only; all other released frame fields exactly match canonical Data.',
              'training_started': False}
    write_json(RESULT / 'release_manifest.json', result)
    return result


def evaluate(*, gpu='auto', wait=False, plots=True, dry_run=False):
    if dry_run:
        return {'writes': False, 'training_started': False, 'models': 12, 'test_renders': 316,
                'result': str(RESULT), 'images': str(OUTPUT)}
    restore()
    numerical_sources = [PROJECT / 'Part1/Tools' / p for p in
                         ('metrics/evaluation.py', 'models/support.py', 'data/splits.py',
                          'data/references.py', 'data/layout.py')]
    numerical_sources.extend((PROJECT / 'Data').glob('*/reference_*.json'))
    identity = {str(p): digest(p) for p in
                [*numerical_sources, ASSET_SPEC, *MANIFESTS.values()]}
    identity_path = RESULT / 'evaluation_identity.json'
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError('Evaluation implementation or Data changed; do not mix different recovery runs')
    write_json(identity_path, identity)
    from Part1.Tools.execution.gpu_guard import query_snapshot
    environment = {**os.environ, 'P4_ROOT': str(PROJECT), 'P4_ENV': sys.prefix,
                   'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
                   'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    for name, relative in [('XDG_CACHE_HOME', 'cache'), ('TORCH_EXTENSIONS_DIR', 'cache/torch_extensions')]:
        environment[name] = str(ASSETS / relative)
    from Part1.Tools.configs.paths import TORCH_HOME, HF_HOME
    environment.update(TORCH_HOME=str(TORCH_HOME), HF_HOME=str(HF_HOME), HF_HUB_CACHE=str(HF_HOME/'hub'), HUGGINGFACE_HUB_CACHE=str(HF_HOME/'hub'), TRANSFORMERS_CACHE=str(HF_HOME/'hub'))
    for scene in SCENES:
        for method in METHODS:
            model = part1_directory(scene, method)
            destination = RESULT / scene / method
            images = OUTPUT / scene / method
            receipt = destination / 'complete.json'
            if receipt.exists():
                for relative, expected in read_json(receipt)['artifacts'].items():
                    if digest(PROJECT / relative) != expected:
                        raise ValueError('A completed evaluation artifact changed')
                continue
            destination.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-B', '-m', 'Part1.Tools.execution.gpu_guard', '--gpu', str(gpu), '--',
                       sys.executable, '-B', '-m', 'Part1.Tools.metrics.evaluation',
                       '--manifest', str(model / 'scene.json'), '--image-manifest', str(MANIFESTS[scene]),
                       '--initialization', str(model),
                       '--model', str(model), '--iteration', '3000', '--split', 'test',
                       '--output', str(destination), '--renders', str(images)]
            while True:
                if any(digest(PROJECT / path) != expected for path, expected in identity.items()):
                    raise ValueError('Evaluation implementation or Data changed while queued')
                snapshot = query_snapshot()
                idle = [g for g in snapshot.gpus if snapshot.idle(g) and (gpu == 'auto' or str(g.index) == str(gpu))]
                if not idle:
                    if not wait:
                        raise RuntimeError('No idle GPU; use --wait-for-gpu to queue the checkpoint evaluation')
                    write_json(RESULT / 'progress.json', {'state': 'waiting_for_idle_gpu', 'scene': scene,
                                                         'method': method, 'training_started': False})
                    print(f'Waiting for an idle GPU: {scene}/{method}', flush=True)
                    time.sleep(45)
                    continue
                print(f'Rendering and scoring: {scene}/{method}', flush=True)
                write_json(RESULT / 'progress.json', {'state': 'evaluating', 'scene': scene, 'method': method,
                                                     'training_started': False})
                with (destination / 'evaluation.log').open('a') as stream:
                    result = subprocess.run(command, cwd=PROJECT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode == 3 and wait:
                    time.sleep(45)
                    continue
                if result.returncode:
                    raise RuntimeError(f'Checkpoint evaluation failed; inspect {destination / "evaluation.log"}')
                break
            artifacts = [destination / 'metrics.json', *sorted(images.glob('*_render.png'))]
            write_json(receipt, {'artifacts': {str(p): digest(p) for p in artifacts},
                                 'checkpoint_sha256': digest(model / 'point_cloud.ply'),
                                 'evaluation_identity_sha256': digest(identity_path),
                                 'command': command, 'training_started': False})
    result = collect()
    if plots:
        from Part1.Evaluation.generate import generate
        generate(PROJECT/'Part1/Result',PROJECT/'Part1/Output')
    update_documentation(result)
    write_json(RESULT / 'progress.json', {'state': 'complete', **result, 'training_started': False})
    return result


def update_documentation(recovery):
    """Refresh section tables and the combined page after complete recovery."""
    if recovery['models'] != 12 or recovery['test_renders'] != 316:
        raise ValueError('README recovery publication requires all 12 models and 316 views.')
    from Part1.Evaluation.project_readme import build
    build()


def collect(*, publish=True):
    """Publish all test images and compare fresh float-image scores with historical means."""
    original = historical_scores()
    frames, comparisons = [], []
    for scene in SCENES:
        manifest = verify_bundle(scene)
        test = [f for f in manifest['frames'] if f['split'] == 'test']
        for method in METHODS:
            destination = RESULT / scene / method
            receipt = read_json(destination / 'complete.json')
            for relative, expected in receipt['artifacts'].items():
                if digest(PROJECT / relative) != expected:
                    raise ValueError('Completed rendering or metric record changed')
            score = read_json(destination / 'metrics.json')
            if [r['name'] for r in score['per_view']] != [f['name'] for f in test]:
                raise ValueError('Released evaluation did not cover the frozen test set')
            base = {'dataset': scene, 'method': method, 'stage': '3000', 'split': 'test', 'seed': 42,
                    'source_run': 'release_3k', 'protocol_id': 'historical-native-resolution-fixed-3k'}
            comparison = {**base, 'evaluation_gpu': score['evaluation_gpu_name'],
                          'gaussian_count': score['gaussian_count'], 'ate_rmse': score['pose_alignment']['ate_rmse_reference_units'],
                          'checkpoint_sha256': score['checkpoint_sha256']}
            for metric, name in [('psnr', 'psnr'), ('ssim', 'ssim'), ('lpips', 'lpips_vgg')]:
                old = float(original[scene, method]['historical_' + metric])
                new = score[name]
                mean = sum(r[name] for r in score['per_view']) / len(test)
                if not math.isclose(new, mean, abs_tol=1e-10):
                    raise ValueError('Per-image metrics disagree with their aggregate')
                comparison.update({f'historical_{metric}': old, f'recomputed_{metric}': new,
                                   f'delta_{metric}': new - old})
            comparisons.append(comparison)
            for frame, score_row in zip(test, score['per_view']):
                image_id = Path(frame['name']).stem
                image = OUTPUT / scene / method / (image_id + '_render.png')
                frames.append({**base, 'image_id': image_id, 'psnr': score_row['psnr'], 'ssim': score_row['ssim'],
                               'lpips': score_row['lpips_vgg'], 'render_path': str(image.relative_to(PROJECT)),
                               'reference_path': str(Path(frame['image_path']).relative_to(PROJECT))})
    if publish:
        keys = ('dataset', 'method', 'stage', 'split', 'seed')
        merge_csv(PROJECT / 'Part1/Result/per_image_metrics.csv', frames, (*keys, 'image_id'))
        merge_csv(PROJECT / 'Part1/Result/checkpoint_verification.csv', comparisons, keys)
    return {'models': len(comparisons), 'test_renders': len(frames),
            'max_absolute_metric_differences': {k: max(abs(r['delta_' + k]) for r in comparisons)
                                               for k in ('psnr', 'ssim', 'lpips')}}
