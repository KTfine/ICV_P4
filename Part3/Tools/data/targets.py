"""Execute the tuned per-round target selector and share its generated outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np

from Part3.Tools.models.geometry import interpolate_camera, projection_support
from Part3.Tools.records.storage import digest, read_json, write_json


def target_camera(a, b, fraction):
    return {
        'id': f"{a['id']}_{b['id']}_{fraction:g}",
        'c2w': interpolate_camera(a['c2w'], b['c2w'], fraction),
        'K': a['K'].copy(), 'width': a['width'], 'height': a['height'],
        'reference_ids': [a['id'], b['id']], 'fraction': fraction,
    }


def render_candidate(model, camera, a, b, config):
    render, depth = model.rgb_depth(camera)
    tolerance = config['geometry']['occlusion_depth_tolerance']
    score_a, _ = projection_support(depth, camera, a, a['depth'], tolerance)
    score_b, _ = projection_support(depth, camera, b, b['depth'], tolerance)
    return camera, render, score_a, score_b, depth


def select_targets(model, views, config):
    """Original tuned rule, evaluated on the current scene before each round."""
    candidates = []
    policy = config['view_selection']
    for a, b in zip(views[:-1], views[1:]):
        for fraction in policy['interpolation_fractions']:
            camera = target_camera(a, b, fraction)
            candidate = render_candidate(model, camera, a, b, config)
            overlap = float(((candidate[2] > 0) & (candidate[3] > 0)).mean())
            if overlap < policy['min_overlap']:
                continue
            candidates.append(candidate)
    audit = {'eligible_candidates': len(candidates)}
    if len(candidates) > policy['max_views']:
        ids = np.linspace(0, len(candidates) - 1, policy['max_views']).round().astype(int)
        candidates = [candidates[i] for i in ids]
    if not candidates:
        raise RuntimeError('No interpolated training-camera pair passed the frozen overlap threshold.')
    audit['selected_candidates'] = len(candidates)
    return candidates, audit


def selection_identity(views, config, source_hashes):
    cameras = [{k: v[k].tolist() if isinstance(v[k], np.ndarray) else v[k]
                for k in ('id', 'K', 'c2w', 'width', 'height')} for v in views]
    return {
        'dataset': config['scenes'][0], 'seed': config['seed'],
        'r0_sha256': source_hashes,
        'training_cameras_sha256': hashlib.sha256(
            json.dumps(cameras, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        'view_selection': config['view_selection'], 'geometry': config['geometry'],
    }


def targets_for_round(model, views, config, round_number, result_directory, source_hashes):
    """Generate targets, or reuse the same round of a completed comparison arm.

    Shared plans are outputs of this experiment, never bundled image lists.
    Camera matrices are recomputed from the registered training predictions.
    """
    if round_number not in (1, 2):
        raise ValueError('Target selection requires round 1 or 2.')
    identity = selection_identity(views, config, source_hashes)
    source_arm = config['target_source_arm']
    name = f'targets_R{round_number}.json'
    if config['arm'] == source_arm:
        candidates, audit = select_targets(model, views, config)
        audit.update(mode='per_round', selection_state=f'R{round_number - 1}')
    else:
        directory = Path(config['target_plan_dir'])
        receipt = read_json(directory / 'completion.json')
        path = directory / name
        if receipt['result_sha256'] != digest(directory / 'results.json'):
            raise ValueError('Target-source result changed after completion.')
        if receipt.get('target_sha256', {}).get(name) != digest(path):
            raise ValueError('Target-source selection changed after completion.')
        record = read_json(path)
        if (record['identity'] != identity or record['round'] != round_number
                or record['arm'] != source_arm or record['selection']['mode'] != 'per_round'):
            raise ValueError('Target-source inputs, round or selection method differ.')
        selected = record['selected']
        if not 0 < len(selected) <= config['view_selection']['max_views']:
            raise ValueError('Invalid shared target budget.')
        lookup = {v['id']: v for v in views}
        adjacent = {(a['id'], b['id']) for a, b in zip(views[:-1], views[1:])}
        candidates = []
        seen = set()
        for value in selected:
            pair = tuple(value['reference_ids'])
            fraction = value['fraction']
            if pair not in adjacent or fraction not in config['view_selection']['interpolation_fractions']:
                raise ValueError('Shared target is not an allowed training interpolation.')
            a, b = [lookup[key] for key in pair]
            camera = target_camera(a, b, fraction)
            if camera['id'] != value['id'] or camera['id'] in seen:
                raise ValueError('Invalid or repeated shared target ID.')
            seen.add(camera['id'])
            # Recompute support for this arm, without changing the shared target set.
            candidates.append(render_candidate(model, camera, a, b, config))
        audit = {'mode': 'shared_round', 'source_arm': source_arm,
                 'source_sha256': digest(path), 'selected_candidates': len(candidates),
                 'selection_state': record['selection']['selection_state']}
    record = {'schema_version': 1, 'identity': identity, 'arm': config['arm'],
              'round': round_number, 'selection': audit,
              'selected': [{key: candidate[0][key] for key in ('id', 'reference_ids', 'fraction')}
                           for candidate in candidates]}
    write_json(Path(result_directory) / name, record)
    return candidates
