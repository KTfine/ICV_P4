#!/usr/bin/env python3
"""Strict 3k budget adapter for the two retained reference-intrinsics arms.

The original trainer and initialization sidecars stay unchanged. Only this
process replaces its recipe checks with checks permitting the declared budget
change; all camera/depth context validation and scene construction are retained.
Use --check for CPU preparation. Training must run through run_gpu.sh.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import p1_train as trainer
from p1_train_support import (PROJECT_ROOT, file_hash, initialization_context,
                              project_path, require_single_gpu_environment, write_json)

CONDITIONS = ('pred-k-pred-pose', 'ref-k-pred-pose')
STEPS = [1000, 3000]
OLD_STEPS = [1000, 3000, 7000, 15000, 30000]
MANIFEST = 'data/part1-re10k-v2/re10k-1/scene.json'
INPUTS = {
    CONDITIONS[0]: ('initialization/part1-re10k-v2/re10k-1/vggt',
                    'outputs/part1-re10k-v2/re10k-1/vggt'),
    CONDITIONS[1]: ('initialization/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose',
                    'outputs/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose'),
}
OUTPUT_ROOT = 'outputs/part1-referencek3k-v1/re10k-1'
MODEL_PATH_FIELDS = {'source_path', 'model_path'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def same(actual, expected, field):
    if actual != expected:
        raise ValueError('Paired 3k recipe mismatch: ' + field)


def validate_config(config):
    same(config['schema_version'], 1, 'schema_version')
    same(config['scene'], 're10k-1', 'scene')
    same(config['manifest'], MANIFEST, 'manifest')
    same(config['model_root'], OUTPUT_ROOT, 'model_root')
    same(list(config['arms']), list(CONDITIONS), 'arms')
    for name, (initialization, baseline) in INPUTS.items():
        same(config['arms'][name], {'initialization': initialization, 'baseline_model': baseline}, name)
    same(config['training']['iterations'], 3000, 'execution cap')
    same(config['training']['validation_iterations'], STEPS, 'observation nodes')
    same(config['training']['seed'], 42, 'seed')
    same(config['cpu_threads'], 4, 'cpu threads')
    return config


def validate_original_pair(protocols, config):
    """Both historical arms must be the same original full training recipe."""
    baseline = protocols[CONDITIONS[0]]
    for name in CONDITIONS:
        old = protocols[name]
        for flag in ('test_rgb_used_for_training', 'exposure_optimization', 'camera_optimization'):
            same(old.get(flag), False, name + ' ' + flag)
        same(old.get('checkpoint'), None, 'uninterrupted original baseline')
        same(old['seed'], 42, 'original seed')
        same(old['optimization'], config['original_optimization'], name + ' original optimizer')
        same(old['pipeline'], config['pipeline'], name + ' original pipeline')
        same(old['validation_iterations'], OLD_STEPS, 'original nodes')
        same(old['resolved_training_configuration'],
             {**config['training'], 'iterations': 30000, 'validation_iterations': OLD_STEPS},
             name + ' original resolved recipe')
        for field in ('optimization', 'pipeline', 'resolved_training_configuration', 'seed', 'manifest_sha256'):
            same(old[field], baseline[field], 'matching original pair ' + field)
        same({k:v for k,v in old['model'].items() if k not in MODEL_PATH_FIELDS},
             {k:v for k,v in baseline['model'].items() if k not in MODEL_PATH_FIELDS},
             'matching original model settings')


def validate_input_binding(protocol, *, manifest, initialization):
    for field, path in (('manifest_sha256', manifest),
                        ('cameras_sha256', initialization/'cameras.json'),
                        ('points_sha256', initialization/'points.ply')):
        same(file_hash(path), protocol[field], 'retained input ' + field)


def validate_arm_context(condition, context, protocols):
    old = protocols[condition]
    same(context, old.get('initialization_context'), 'retained initialization context')
    if condition == CONDITIONS[0]:
        same(context, None, 'prediction-only control context')
        return
    if context is None:
        raise ValueError('Reference-K sidecar is required')
    checks = {'kind': 'camera-depth-oracle', 'variant': 'ref-k-pred-pose',
              'baseline_initialization': INPUTS[CONDITIONS[0]][0],
              'baseline_model': INPUTS[CONDITIONS[0]][1],
              'cameras_extent_policy': 'normal', 'evaluation_alignment_policy': 'normal_train_fit',
              'reference_conditioned_depth_prediction': False,
              'reference_usage': {'training_K': True, 'training_pose': False,
                                  'heldout_fit_or_optimization': False}}
    for field, value in checks.items():
        same(context.get(field), value, 'reference K ' + field)
    if 'fixed_evaluation_alignment' in context or 'fixed_cameras_extent' in context:
        raise ValueError('Reference-K diagnostic must retain normal per-arm normalization')


def validate_budget_recipe(old, *, model, optimizer, pipeline, seed, resolved):
    """Permit exactly the execution limit and observation-node changes."""
    same(vars(optimizer), {**old['optimization'], 'iterations': 3000}, 'optimizer except cap')
    same(vars(pipeline), old['pipeline'], 'pipeline')
    same(seed, old['seed'], 'seed')
    same(resolved, {**old['resolved_training_configuration'], 'iterations': 3000,
                    'validation_iterations': STEPS}, 'resolved recipe except cap/nodes')
    same({k:v for k,v in vars(model).items() if k not in MODEL_PATH_FIELDS},
         {k:v for k,v in old['model'].items() if k not in MODEL_PATH_FIELDS}, 'model settings')


def preflight(root, config_path, condition):
    root = Path(root).resolve()
    config_path = project_path(config_path, 'paired 3k config', root=root)
    config = validate_config(read(config_path))
    manifest = project_path(root/config['manifest'], 'manifest', root=root)
    protocols, contexts, inputs, hashes = {}, {}, {}, {}
    for name in CONDITIONS:
        arm = config['arms'][name]
        initialization = project_path(root/arm['initialization'], 'initialization', root=root)
        protocol_path = project_path(root/arm['baseline_model']/'training_protocol.json',
                                     'original paired protocol', root=root)
        old = read(protocol_path)
        # Resolve before hashing, so input links cannot escape this project.
        for filename in ('cameras.json', 'points.ply'):
            project_path(initialization/filename, filename, root=root)
        same(project_path(old['initialization'], 'original initialization', root=root),
             initialization, 'original initialization path')
        same(project_path(old['manifest'], 'original manifest', root=root), manifest, 'original manifest path')
        validate_input_binding(old, manifest=manifest, initialization=initialization)
        protocols[name] = old
        contexts[name] = initialization_context(initialization, manifest, project_root=root)
        inputs[name] = initialization
        hashes[name] = {'original_protocol_sha256': file_hash(protocol_path),
                        **{k:old[k] for k in ('manifest_sha256', 'cameras_sha256', 'points_sha256')}}
    validate_original_pair(protocols, config)
    for name in CONDITIONS:
        validate_arm_context(name, contexts[name], protocols)
    repo = project_path(root/'external/gaussian-splatting', 'upstream repo', root=root)
    locked = read(project_path(root/'configs/part1-source-lock.json', 'source lock', root=root))
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    same(commit, locked['gaussian-splatting']['commit'], 'upstream commit')
    output = project_path(root/config['model_root']/condition, 'new output', must_exist=False, root=root)
    sources = {name: file_hash(project_path(root/path, 'training source', root=root)) for name, path in
               (('adapter', 'scripts/p1_referencek3k_train.py'), ('trainer', 'scripts/p1_train.py'),
                ('train_support', 'scripts/p1_train_support.py'), ('upstream_train', 'external/gaussian-splatting/train.py'))}
    record = {'schema_version': 1, 'status': 'validated', 'condition': condition,
              'iterations': 3000, 'validation_iterations': STEPS, 'seed': 42,
              'config_sha256': file_hash(config_path), 'original_pair': hashes, 'source_sha256': sources,
              'upstream_commit': commit, 'allowed_changes': ['optimization.iterations',
              'resolved_training_configuration.iterations', 'resolved_training_configuration.validation_iterations'],
              'input_policy': 'Reuse the retained coherent per-arm initialization unchanged; no network inference or BA.',
              'alignment_policy': 'Normal per-arm camera extent and train-only evaluation fit.',
              'timing_policy': 'Paired quality diagnostic only; no clean-runtime comparison is inferred.'}
    return config, manifest, inputs[condition], output, repo, protocols, contexts, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/part1-referencek3k-v1.json'))
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--check', action='store_true', help='CPU-only input/context and recipe preflight')
    args = parser.parse_args(argv)
    if not args.check:
        require_single_gpu_environment()
    root = PROJECT_ROOT.resolve()
    config_path = args.config if args.config.is_absolute() else root/args.config
    config, manifest, initialization, output, repo, protocols, contexts, record = preflight(root, config_path, args.condition)
    sys.path.insert(0, str(repo))
    from arguments import ModelParams, OptimizationParams, PipelineParams
    defaults = argparse.ArgumentParser()
    mg, og, pg = ModelParams(defaults), OptimizationParams(defaults), PipelineParams(defaults)
    options = defaults.parse_args([])
    options.source_path, options.model_path = str(initialization), str(output)
    options.resolution, options.data_device, options.eval = 1, 'cpu', True
    options.train_test_exp, options.depths, options.sh_degree, options.iterations = False, '', 3, 3000
    options.depth_l1_weight_init = options.depth_l1_weight_final = 0.0
    options.exposure_lr_init = options.exposure_lr_final = 0.0
    model, optimizer, pipeline = mg.extract(options), og.extract(options), pg.extract(options)
    resolved = trainer.validate_expected_training(config, iterations=3000, seed=42, model=model,
                                                  optimizer=optimizer, checkpoints=STEPS)
    validate_budget_recipe(protocols[args.condition], model=model, optimizer=optimizer,
                           pipeline=pipeline, seed=42, resolved=resolved)
    if output.exists():
        raise ValueError('Paired 3k output already exists; inspect it rather than overwrite or resume')
    if args.check:
        print(json.dumps({'status': 'ready', 'condition': args.condition,
                          'output': str(output.relative_to(root)), 'gpu_work': False}))
        return 0

    # These two process-local hooks are strict validators, not disabled checks.
    # The original trainer still validates each sidecar and constructs the scene.
    original_expected, original_baseline = trainer.validate_expected_training, trainer.validate_baseline_recipe
    original_argv = sys.argv

    def checked_expected(expected, **kwargs):
        value = original_expected(expected, **kwargs)
        validate_budget_recipe(protocols[args.condition], model=kwargs['model'], optimizer=kwargs['optimizer'],
                               pipeline=pipeline, seed=kwargs['seed'], resolved=value)
        return value

    def checked_baseline(context, **kwargs):
        same(context, contexts[args.condition], 'context rechecked before CUDA setup')
        validate_budget_recipe(protocols[CONDITIONS[0]], **kwargs)

    trainer.validate_expected_training, trainer.validate_baseline_recipe = checked_expected, checked_baseline
    output.mkdir(parents=True, exist_ok=False)
    audit_path = output/'paired_budget_protocol.json'
    record['status'] = 'running'
    write_json(audit_path, record)
    sys.argv = [str(root/'scripts/p1_train.py'), '--manifest', str(manifest), '--initialization', str(initialization),
                '--output', str(output), '--repo', str(repo), '--iterations', '3000', '--seed', '42',
                '--cpu-threads', '4', '--expected-protocol', str(config_path)]
    try:
        trainer.main()
        protocol = read(output/'training_protocol.json')
        validate_budget_recipe(protocols[args.condition], model=SimpleNamespace(**protocol['model']),
                               optimizer=SimpleNamespace(**protocol['optimization']),
                               pipeline=SimpleNamespace(**protocol['pipeline']), seed=protocol['seed'],
                               resolved=protocol['resolved_training_configuration'])
        same(protocol.get('initialization_context'), contexts[args.condition], 'recorded context')
        same(protocol['validation_iterations'], STEPS, 'recorded observation nodes')
        same(read(output/'training_status.json')['status'], 'complete', 'training completion')
        for step in STEPS:
            model_path = output/f'point_cloud/iteration_{step}/point_cloud.ply'
            if not model_path.is_file() or model_path.stat().st_size == 0:
                raise ValueError('Missing saved paired model')
            same(read(model_path.with_name('metadata.json'))['iteration'], step, 'checkpoint metadata')
        # The paired metadata is complete only if its frozen inputs still match.
        _, _, _, _, _, _, _, final_record = preflight(root, config_path, args.condition)
        for key in ('config_sha256', 'original_pair', 'source_sha256', 'upstream_commit'):
            same(final_record[key], record[key], 'unchanged provenance ' + key)
        record.update(status='complete', training_protocol_sha256=file_hash(output/'training_protocol.json'))
        write_json(audit_path, record)
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        write_json(audit_path, record)
        raise
    finally:
        trainer.validate_expected_training, trainer.validate_baseline_recipe = original_expected, original_baseline
        sys.argv = original_argv
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
