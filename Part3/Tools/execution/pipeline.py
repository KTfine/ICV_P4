"""GPU execution, private artifacts and resumable all-scene experiment orchestration."""
from Part1.Tools.configs.paths import PRETRAINED, environment_python
import gc
import hashlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from Part3.Tools.configs.settings import ROOT, CACHE, ASSETS
from Part3.Tools.data.dataset import part2_modules, load_source, training_views
from Part3.Tools.records.storage import write_json, read_json, save_image, digest

def configure():
    from Part1.Tools.configs.paths import configure_pretrained
    configure_pretrained()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['DIFFUSERS_OFFLINE'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    part2_modules()['runtime'].configure_environment()

def json_view(view):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in view.items() if key not in ('image', 'depth', 'mask')}

def source_summary(source):
    return {key: str(value) if isinstance(value, Path) else value for key, value in source.items()}

def prepare_geometry(views, config, workspace):
    identity = {'resolution': config['geometry']['resolution'], 'weights_sha256': digest(PRETRAINED / 'DA3-BASE/model.safetensors'), 'views': [{**json_view(v), 'rgb_sha256': hashlib.sha256(v['image'].tobytes()).hexdigest()} for v in views]}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_root = ASSETS / 'training_geometry'
    cache_root.mkdir(parents=True, exist_ok=True)
    directory = cache_root / key
    with (cache_root / f'{key}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory.mkdir(exist_ok=True)
        complete = directory / 'depth_complete.json'
        if not complete.exists():
            records = []
            for view in views:
                image_path = directory / f"{view['id']}.png"
                view['image'].save(image_path)
                records.append({**json_view(view), 'image_path': str(image_path), 'depth_path': str(directory / f"{view['id']}.npy")})
            request = directory / 'depth_request.json'
            write_json(request, {'views': records, 'resolution': config['geometry']['resolution']})
            command = [str(environment_python('part2')), '-B', '-m', 'Part3.Tools.models.depth', '--depth-request', str(request)]
            with (directory / 'depth.log').open('w') as log:
                subprocess.run(command, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT, check=True, env=os.environ.copy())
            write_json(directory / 'identity.json', identity)
        elif read_json(directory / 'identity.json') != identity:
            raise ValueError('Training geometry cache identity mismatch.')
    link = workspace / 'training_geometry'
    if not link.exists():
        link.symlink_to(directory, target_is_directory=True)
    for view in views:
        view['depth'] = np.load(directory / f"{view['id']}.npy")
    return views


def generate_views(model, views, config, workspace, round_number, result_directory, source_hashes):
    from Part3.Tools.models.geoquery import GeoQueryRefiner
    from Part3.Tools.models.components.confidence import BRPOConfidence
    from Part3.Tools.models.geometry import fuse
    from Part3.Tools.configs.components import enabled, settings
    directory = workspace / f'generation_R{round_number}'
    directory.mkdir(exist_ok=True)
    lookup = {v['id']: v for v in views}
    from Part3.Tools.data.targets import targets_for_round
    candidates = targets_for_round(model, views, config, round_number,
                                   result_directory, source_hashes)
    auxiliary = None
    if config['restoration'].get('temporal'):
        from Part3.Tools.models.components.temporal import generate
        auxiliary = generate(model, views, candidates, config['restoration']['temporal'], directory, round_number, config['seed'], model.temporal_camera_scale)
    refiner = GeoQueryRefiner(config['restoration'])
    restored = []
    extra_versions = {}
    for i, (camera, render, score_a, score_b, depth) in enumerate(candidates):
        references = [lookup[key] for key in camera['reference_ids']]
        restoration_input = render
        seed = config['seed'] + round_number * 10000 + i
        image_a = refiner.restore(restoration_input, references[0], camera, seed)
        image_b = refiner.restore(restoration_input, references[1], camera, seed)
        from Part3.Tools.models.geometry import additional_reference
        third = additional_reference(depth, camera, views, config['geometry']['occlusion_depth_tolerance'])
        camera['restoration_reference_ids'] = list(camera['reference_ids'])
        if third is not None:
            reference_c, score_c, coverage = third
            image_c = refiner.restore(restoration_input, reference_c, camera, seed)
            extra_versions[camera['id']] = {'image': image_c, 'support': score_c, 'reference_id': reference_c['id'], 'visible_fraction': coverage}
            camera['restoration_reference_ids'].append(reference_c['id'])
        image, supported = fuse(render, image_a, image_b, score_a, score_b)
        gate = None
        target_dir = directory / camera['id']
        target_dir.mkdir(parents=True, exist_ok=True)
        if config['saving']['restoration_diagnostics']:
            for name, value in (('render', render), ('reference_a_restoration', image_a), ('reference_b_restoration', image_b), ('fused', image)):
                save_image(target_dir / f'{name}.png', value)
        restored.append((camera, image, supported, references, target_dir, gate, render, image_a, image_b, score_a, score_b))
        print(f"R{round_number} restoration {i + 1}/{len(candidates)}: {camera['id']}", flush=True)
    refiner.close()
    del refiner
    write_json(directory / 'restoration_versions.json', {'requested_versions': 3, 'generated_versions': [{'target_id': c[0]['id'], 'reference_ids': c[0].get('restoration_reference_ids', c[0]['reference_ids'])} for c in candidates], 'third_reference_rule': 'largest geometry-visible target fraction among remaining registered Sparse training views; ID tie break', 'brpo_references': 'unchanged original interpolation pair', 'restoration_calls': 2 * len(candidates) + len(extra_versions)})
    if enabled(config, 'had_fusion'):
        from Part3.Tools.models.components.had import score_and_fuse
        restored = score_and_fuse(restored, settings(config), directory, views, extra_versions)
    if not enabled(config, 'had_fusion') and extra_versions:
        combined=[]
        for camera,image,supported,references,target_dir,gate,render,a,b,sa,sb in restored:
            third=extra_versions.get(camera['id'])
            if third is not None:
                sc=third['support'];denominator=sa+sb+sc
                supported=denominator>1e-8
                weighted=sa[...,None]*a+sb[...,None]*b+sc[...,None]*third['image']
                image=np.where(supported[...,None],weighted/np.maximum(denominator[...,None],1e-8),render)
            combined.append((camera,image.astype(np.float32),supported,references,target_dir,gate,render,a,b,sa,sb))
        restored=combined
    if auxiliary is not None:
        from Part3.Tools.models.components.temporal import mix_and_score
        restored = mix_and_score(restored, auxiliary, config['restoration']['temporal'], config, directory, views)
    confidence = BRPOConfidence(config['confidence'])
    accepted, audits = ([], [])
    for camera, image, supported, references, target_dir, gate, render, image_a, image_b, score_a, score_b in restored:
        mask, audit = confidence.mask(image, camera, references, supported)
        if gate is not None:
            audit['mean_auxiliary_factor_on_valid_pixels'] = float(gate[mask > 0].mean()) if (mask > 0).any() else 0.0
            mask = mask * gate
            audit['brpo_valid_fraction'] = audit['valid_fraction']
            audit['valid_fraction'] = float((mask > 0).mean())
            audit['accepted'] = audit['valid_fraction'] >= config['confidence']['min_valid_fraction']
        reliability = 1.0
        audit['loss_scale'] = reliability
        audit['mean_pixel_weight'] = float(mask.mean())
        if config['saving']['restoration_diagnostics']:
            save_image(target_dir / 'confidence.png', mask)
        np.savez_compressed(target_dir / 'supervision.npz', image=image, mask=mask, raw_render=render)
        audit['target_id'] = camera['id']
        audits.append(audit)
        if audit['accepted']:
            accepted.append({**camera, 'image': image, 'mask': mask, 'loss_scale': reliability})
        print(f"R{round_number} confidence {camera['id']}: accepted={audit['accepted']}, valid={audit['valid_fraction']:.3f}", flush=True)
    confidence.close()
    write_json(directory / 'confidence.json', audits)
    return accepted

def run_scene(scene, config, artifact, output):
    import torch
    from Part3.Tools.models.reconstruction import GaussianScene
    from Part3.Tools.metrics.evaluation import evaluate
    configure()
    p2 = part2_modules()
    p2['runtime'].seed_everything(config['seed'])
    source = load_source(scene, config)
    workspace = artifact / scene
    workspace.mkdir(parents=True, exist_ok=True)
    write_json(workspace / 'source.json', source_summary(source))
    views = training_views(source)
    real_only = config['optimization'].get('supervision_mode') == 'real_only' or config.get('arm') == 'tuned_i3dgs'
    start = time.perf_counter()
    if not real_only:
        prepare_geometry(views, config, workspace)
    geometry_seconds = time.perf_counter() - start
    source_result = source['receipt']
    initial_seconds = source_result['metrics']['total_seconds']
    initialization = source_result['metrics']['initialization_seconds']
    initial_peak_vram = source_result['metrics']['peak_vram_gb']
    results = {'dataset': scene, 'rounds': {}, 'config': config, 'geometry_seconds': geometry_seconds}
    upstream = CACHE / 'upstream/i3dgs'
    with p2['runtime'].upstream_context(upstream):
        model = GaussianScene(source, config['optimization'], config.get('method'), seed=config['seed'])
        torch.cuda.reset_peak_memory_stats()

        def timing(cumulative, generation=0.0, update=0.0):
            return {'cumulative_seconds': cumulative, 'generation_seconds': generation, 'update_seconds': update, 'r0_initialization_seconds': initialization, 'peak_vram_gb': max(initial_peak_vram, torch.cuda.max_memory_allocated() / 2 ** 30)}
        results['rounds']['R0'] = evaluate(model, source, workspace / 'R0', timing(initial_seconds), 0, save_all=config['saving']['all_test_renders'])
        for metric in ('psnr', 'ssim', 'lpips'):
            if config['evaluation_split'] == source_result['evaluation_split'] and abs(results['rounds']['R0']['metrics'][metric] - source_result['metrics'][metric]) > 0.002:
                raise ValueError(f'R0 {metric} does not reproduce the recorded Part 2 checkpoint.')
        print(f'{scene} R0 scoring complete.', flush=True)
        if config.get('arm') == 'tuned_i3dgs':
            write_json(workspace / 'results.json', results)
            write_json(output / scene / 'results.json', results)
            return results
        extra_preparation_start = time.perf_counter()
        if config['restoration'].get('temporal') and (not real_only):
            from Part3.Tools.models.components.temporal import prepare_scale
            model.temporal_camera_scale = prepare_scale(model, views, source)
            write_json(workspace / 'temporal_scale.json', {'camera_scale': model.temporal_camera_scale})
        extra_preparation_seconds = time.perf_counter() - extra_preparation_start
        results['extra_preparation_seconds'] = extra_preparation_seconds
        cumulative = initial_seconds + geometry_seconds + extra_preparation_seconds
        for round_number in (1, 2):
            begin = time.perf_counter()
            pseudo_views = [] if real_only else generate_views(
                model, views, config, workspace, round_number, output / scene, source['source_hashes'])
            generation_seconds = time.perf_counter() - begin

            update = model.optimize(views, pseudo_views, model.apply_round(round_number), control=real_only)
            cumulative += generation_seconds + update['seconds']
            destination = workspace / f'R{round_number}'
            destination.mkdir(exist_ok=True)
            if config['saving']['checkpoints']:
                from Part1.Tools.configs.paths import part3_directory
                retained = config['arm'] == 'ours' or round_number == 2
                checkpoint = (part3_directory(config['arm'], scene, f'R{round_number}')
                              if retained else destination / 'checkpoint')
                model.save(checkpoint)
                if config.get('method', {}).get('name') in ('gaussian_dropout', 'had_dropout'):
                    expected = model.rgb_depth(views[0])[0]
                    reloaded = GaussianScene({**source, 'checkpoint': checkpoint}, config['optimization'])
                    difference = float(np.abs(reloaded.rgb_depth(views[0])[0] - expected).max())
                    if difference > 1e-06 or reloaded.scene.hierarchy.active_gaussians_count != model.scene.hierarchy.active_gaussians_count:
                        raise ValueError('Density checkpoint reload changed the scene.')
                    update['checkpoint_reload_max_rgb_difference'] = difference
                    del reloaded
                if not retained:
                    import shutil
                    shutil.rmtree(checkpoint)
            write_json(destination / 'update.json', update)
            results['rounds'][f'R{round_number}'] = evaluate(model, source, destination, timing(cumulative, generation_seconds, update['seconds']), len(pseudo_views), save_all=config['saving']['all_test_renders'])
            write_json(workspace / 'results.json', results)
            print(f'{scene} R{round_number} scoring complete.', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(workspace / 'results.json', results)
    (output / scene).mkdir(parents=True, exist_ok=True)
    write_json(output / scene / 'results.json', results)
    return results
