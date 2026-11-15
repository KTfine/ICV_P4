#!/usr/bin/env python3
"""Bind the published 15k recipe expectations to locally prepared scene files.

CPU only. These JSON files are configuration references, not experiment results.
No previous training run, model, metric or initialization is required or read.
The unchanged trainer still compares all resolved optimizer/pipeline settings
against the fixed recipe, allowing only the declared shorter execution budget.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('re10k-1', 'dl3dv-2', 'waymo-405841')
METHODS = ('colmap', 'vggt', 'omega', 'da3')
ORIGINAL_NODES = [1000, 3000, 7000, 15000, 30000]
TEMPLATE_FIELDS = ('model', 'optimization', 'pipeline', 'seed',
    'resolved_training_configuration', 'validation_iterations',
    'camera_optimization', 'exposure_optimization', 'checkpoint')


def read(path):
    return Path(path).read_text(encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def within(root, name):
    path = Path(name)
    path = (path if path.is_absolute() else root / path).resolve()
    if root not in path.parents:
        raise ValueError('Recipe preparation path must be inside this checkout: ' + str(name))
    return path


def validate_template(template):
    if template.get('schema_version') != 1 or template.get('kind') != 'recipe-template':
        raise ValueError('Expected the published recipe template, not an experimental output')
    for key in TEMPLATE_FIELDS:
        if key not in template:
            raise ValueError('Missing canonical recipe field: ' + key)
    if (template['seed'] != 42 or template['camera_optimization'] is not False or
            template['exposure_optimization'] is not False or template['checkpoint'] is not None):
        raise ValueError('Expected fresh RGB-only training with fixed cameras and exposure')
    optimizer = template['optimization']
    for key, expected in {'iterations': 30000, 'position_lr_max_steps': 30000,
            'densify_until_iter': 15000, 'depth_l1_weight_init': 0.0,
            'depth_l1_weight_final': 0.0, 'exposure_lr_init': 0.0, 'exposure_lr_final': 0.0}.items():
        if optimizer.get(key) != expected:
            raise ValueError('Canonical optimization recipe differs: ' + key)
    resolved = template['resolved_training_configuration']
    if (template['validation_iterations'] != ORIGINAL_NODES or
            resolved.get('validation_iterations') != ORIGINAL_NODES or resolved.get('iterations') != 30000):
        raise ValueError('Canonical recipe must describe the original unchanged 30k schedule')
    if template['model'].get('resolution') != 1 or template['model'].get('sh_degree') != 3:
        raise ValueError('Native resolution and degree-three SH are required')


def prepare(root, config_name, template_name, output_name):
    root = Path(root).resolve()
    config_path, template_path = within(root, config_name), within(root, template_name)
    output_root = within(root, output_name)
    if output_root != root / 'configs/part1-budget15-reference':
        raise ValueError('Generated expectations belong in configs/part1-budget15-reference')
    config, template = json.loads(read(config_path)), json.loads(read(template_path))
    validate_template(template)
    if [scene['scene'] for scene in config['scenes']] != list(SCENES) or config['methods'] != list(METHODS):
        raise ValueError('Expected the three course scenes and four methods')
    if config['iterations'] != 15000 or config['initializer_repetitions'] != 1:
        raise ValueError('Expected the fixed 15k comparison with one initialization')
    pending = []
    for scene in config['scenes']:
        manifest_path = within(root, scene['manifest'])
        manifest = json.loads(read(manifest_path))
        if manifest.get('scene') != scene['scene']:
            raise ValueError('Prepared manifest scene does not match the requested scene')
        counts = {split: sum(f['split'] == split for f in manifest['frames']) for split in ('train', 'val', 'test')}
        if counts != scene['counts']:
            raise ValueError('Prepared manifest split counts differ from the fixed protocol')
        for method in METHODS:
            record = {field: copy.deepcopy(template[field]) for field in TEMPLATE_FIELDS}
            record.update(schema_version=1, kind='recipe-expectation', is_experiment_result=False,
                scene=scene['scene'], method=method, manifest=str(manifest_path),
                manifest_sha256=sha256(manifest_path),
                recipe_template=template_path.relative_to(root).as_posix(),
                recipe_template_sha256=sha256(template_path),
                purpose='Configuration expectation bound to the locally prepared split; no previous training result is represented.')
            path = output_root / scene['scene'] / (method + '.json')
            content = json.dumps(record, indent=2, allow_nan=False) + '\n'
            if path.exists() and read(path) != content:
                raise FileExistsError('Existing recipe expectation differs; preserve it and investigate: ' + str(path))
            pending.append((path, content))
    # Validate all inputs and existing outputs before creating anything.
    for path, content in pending:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8', newline='\n') as handle:
                handle.write(content)
    return {'status': 'complete', 'kind': 'recipe-expectation-generation', 'is_experiment_result': False,
        'count': len(pending), 'files': [path.relative_to(root).as_posix() for path, _ in pending]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', default='configs/part1-budget15-v1.json')
    parser.add_argument('--template', default='configs/part1-budget15-recipe-reference.json')
    parser.add_argument('--output-root', default='configs/part1-budget15-reference')
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.root, args.config, args.template, args.output_root), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
