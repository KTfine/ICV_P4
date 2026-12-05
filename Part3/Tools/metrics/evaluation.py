"""Unchanged Part 2 held-out image metrics and fixed training-support alignment."""
from pathlib import Path
import numpy as np
from Part3.Tools.data.dataset import part2_modules
from Part3.Tools.records.storage import read_json, write_json

def evaluate(model, source, destination, timing, accepted_views, *, save_all=True):
    p2 = part2_modules()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    record = {**source['record'], 'save_all_renders': save_all}
    state = {'poses_c2w': source['poses'], 'total_seconds': timing['cumulative_seconds'], 'initialization_seconds': timing['r0_initialization_seconds'], 'peak_vram_gb': timing['peak_vram_gb']}
    result = p2['evaluation'].evaluate_scene(model, state, record, destination)
    audit = read_json(destination / 'evaluation.json')
    base_alignment = destination.parent / 'fixed_alignment.json'
    if base_alignment.exists():
        expected = read_json(base_alignment)
        for key in ('scale', 'rotation', 'translation'):
            if not np.allclose(audit['alignment'][key], expected[key], atol=1e-10, rtol=0):
                raise ValueError('Evaluation alignment changed between rounds.')
    elif not base_alignment.exists():
        write_json(base_alignment, audit['alignment'])
    metrics = {key: result['metrics'][key] for key in ('psnr', 'ssim', 'lpips', 'ate_rmse', 'rotation_error_deg')}
    metrics['gaussian_count'] = model.scene.hierarchy.active_gaussians_count
    report = {'metrics': metrics, 'per_image': audit['per_frame_scores'], 'timing': timing, 'accepted_views': accepted_views, 'evaluated_ids': record['eval_ids'], 'registered_training_cameras': len(source['poses']), 'alignment': audit['alignment']}
    return report
