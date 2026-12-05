"""Official HAD scoring, isolated from GeoQuery dependencies and GPU residency."""
from pathlib import Path
from Part1.Tools.configs.paths import PRETRAINED
import os
import subprocess
import sys
import numpy as np
from Part3.Tools.configs.settings import ASSETS, ROOT
from Part3.Tools.records.storage import write_json, digest

EXPECTED_SHA256 = 'dd272986eaded1eee8058af4cc619ec94c0dab320942e2549db6d1ea84a2acce'


def fusion_candidates(item, extra_versions):
    camera, _, _, _, _, _, _, a, b, sa, sb = item
    images, support = [a, b], [sa > 0, sb > 0]
    extra = (extra_versions or {}).get(camera['id'])
    if extra is not None:
        images.append(extra['image'])
        support.append(extra['support'] > 0)
    return np.stack(images), np.stack(support)


def fuse_candidates(images, support, confidence, render):
    """Select the highest-confidence supported version, preferring first on ties."""
    if images.shape[:3] != confidence.shape or support.shape != confidence.shape:
        raise ValueError('HAD fusion arrays have incompatible shapes.')
    chosen = np.where(support, confidence, -1).argmax(axis=0)
    valid = support.any(axis=0)
    y, x = np.indices(valid.shape)
    image = np.where(valid[..., None], images[chosen, y, x], render).astype(np.float32)
    selected = confidence[chosen, y, x].astype(np.float32)
    return image, valid, selected, chosen


def score_and_fuse(restored, settings, directory, training_views, extra_versions=None):
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_had_cameras", ASSETS / "upstream/HAD/examples/utils.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    interpolator = api.CameraPoseInterpolator(rotation_weight=1.0, translation_weight=1.0)
    requests, reference_audit = [], {}
    for item in restored:
        camera, image, supported, references, target_dir, gate, render, a, b, sa, sb = item
        eligible = [v for v in training_views if v['id'] not in camera.get('excluded_reference_ids', [])]
        distances = [interpolator.compute_pose_distance(v['c2w'], camera['c2w']) for v in eligible]
        if not np.isfinite(distances).all() or len(eligible) < 3:
            raise ValueError('HAD needs three finite registered training references.')
        score_refs = [eligible[i] for i in np.argsort(distances)[:3]]
        reference_audit[camera['id']] = [v['id'] for v in score_refs]
        images, _ = fusion_candidates(item, extra_versions)
        count = len(images)
        request = target_dir / 'had_input.npz'
        np.savez_compressed(request, ref_images=np.stack([np.asarray(r['image']) for r in score_refs]),
            ref_c2w=np.stack([r['c2w'] for r in score_refs]), ref_intrinsics=np.stack([r['K'] for r in score_refs]),
            target_c2w=np.stack([camera['c2w']] * count), target_intrinsics=np.stack([camera['K']] * count),
            hallucinated_images=images, pred_images=np.stack([render] * count))
        requests.append(str(request))
    write_json(directory / 'had_requests.json', requests)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ASSETS / 'had_dependencies') + os.pathsep + env.get('PYTHONPATH', '')
    with (directory / 'had.log').open('w') as log:
        subprocess.run([sys.executable, '-B', '-m', 'Part3.Tools.models.components.had', str(directory / 'had_requests.json')],
                       cwd=ROOT.parent, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    output, audits = [], []
    for item in restored:
        camera, image, supported, references, target_dir, gate, render, a, b, sa, sb = item
        confidence = np.load(target_dir / 'had_confidence.npy')
        # The released head predicts 1 - RGB MAE. Maximizing confidence is
        # equivalent to minimizing the paper's hallucination-error score.
        images, supports = fusion_candidates(item, extra_versions)
        image, supported, selected, chosen = fuse_candidates(images, supports, confidence, render)
        np.save(target_dir / 'selected_confidence.npy', selected)
        gate = (selected > settings['confidence_threshold']).astype(np.float32) if settings['confidence_threshold'] else None
        audits.append({'target_id': camera['id'], 'mean_confidence': float(selected[supported].mean()),
                       'reference_a_fraction': float((chosen[supported] == 0).mean()),
                       'version_count': len(images),
                       'selection_fraction_by_version': [float((chosen[supported] == k).mean()) for k in range(len(images))],
                       'restoration_reference_ids': camera.get('restoration_reference_ids', camera['reference_ids']),
                       'confidence_threshold': settings['confidence_threshold'], 'scoring_reference_ids': reference_audit[camera['id']]})
        output.append((camera, image, supported, references, target_dir, gate, render, a, b, sa, sb))
        (target_dir / 'had_input.npz').unlink()
    write_json(directory / 'had_audit.json', audits)
    return output


def score_requests(path):
    import importlib.util
    import importlib
    import torch
    import torch.nn.functional as F
    from easydict import EasyDict as edict
    from omegaconf import OmegaConf
    from Part3.Tools.records.storage import read_json
    root = ASSETS / 'upstream/HAD'
    checkpoint = PRETRAINED / 'HAD/ckpt_0000000000010000.pt'
    if digest(checkpoint) != EXPECTED_SHA256:
        raise ValueError('HAD checkpoint checksum mismatch.')
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('official_had_scoring', root / 'scripts/run_lvsm_hallucination.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    config = edict(OmegaConf.load(root / 'LVSM/configs/LVSM_scene_decoder_only_conf_512.yaml'))
    module, name = config.model.class_name.rsplit('.', 1)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = getattr(importlib.import_module('LVSM.' + module), name)(config)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = saved['model'] if 'model' in saved else saved
    model.load_state_dict(state, strict=True)
    model = model.cuda()
    # The released class overrides train() without returning self, so eval()
    # must not be chained or assigned. The forward network stays unchanged.
    model.eval()
    model.requires_grad_(False)
    del saved, state
    h, w, device = 360, 640, torch.device('cuda')
    with torch.no_grad():
        for request in read_json(path):
            data = np.load(request)
            refs, images, pred = data['ref_images'], data['hallucinated_images'], data['pred_images']
            oh, ow = images.shape[1:3]
            ref_images = api.image_array_to_tensor(refs, h, w)[None].cuda()
            hallucinated = api.image_array_to_tensor(images, h, w)[None].cuda()
            predicted = api.image_array_to_tensor(pred, h, w)[None].cuda()
            poses = torch.from_numpy(np.concatenate([data['ref_c2w'], data['target_c2w'][:1]]).astype(np.float32)).cuda()
            poses = api.preprocess_poses(poses)
            ref_pose = poses[:len(refs)][None]
            target_pose = poses[len(refs):][None].expand(1, len(images), 4, 4)
            # Our cameras use integer pixel centers; the official HAD ray helper
            # uses x+0.5/y+0.5. Convert to edge coordinates before resizing.
            ref_intr = api.intrinsic_to_fxfycxcy(data['ref_intrinsics']).copy()
            target_intr = api.intrinsic_to_fxfycxcy(data['target_intrinsics']).copy()
            ref_intr[..., 2:] += 0.5
            target_intr[..., 2:] += 0.5
            ref_intr = api.scale_intrinsics(ref_intr, refs.shape[1], refs.shape[2], h, w)
            target_intr = api.scale_intrinsics(target_intr, oh, ow, h, w)
            ref_intr, target_intr = torch.from_numpy(ref_intr)[None].cuda(), torch.from_numpy(target_intr)[None].cuda()
            ro, rd = api.compute_rays(ref_pose, ref_intr, h, w, device)
            to, td = api.compute_rays(target_pose, target_intr, h, w, device)
            inputs = edict(image=ref_images, c2w=ref_pose, fxfycxcy=ref_intr, ray_o=ro.float(), ray_d=rd.float(),
                           image_h_w=[h,w], difix3D_image=hallucinated, pred_image=predicted)
            target = edict(c2w=target_pose, fxfycxcy=target_intr, ray_o=to.float(), ray_d=td.float(),
                          image_h_w=[h,w], difix3D_image=hallucinated, pred_image=predicted)
            result = model.forward_direct(inputs, target, has_target_image=False)
            confidence = F.interpolate(result['difix3D_conf'][0], size=(oh,ow), mode='bilinear', align_corners=False)[:,0]
            if not torch.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1:
                raise ValueError('Invalid official HAD confidence output.')
            np.save(Path(request).with_name('had_confidence.npy'), confidence.cpu().numpy())
            print('Scored', Path(request).parent.name, float(confidence.mean()), flush=True)
    write_json(Path(path).with_name('had_implementation.json'), {'checkpoint_sha256': EXPECTED_SHA256,
        'weight_loading': 'strict', 'inference_resolution': [h,w], 'precision': 'float32',
        'pixel_convention': 'integer-center K converted to edge-center K by +0.5 principal-point shift before resizing',
        'score': '1 - predicted RGB MAE; larger is more reliable', 'target_rgb_input': False,
        'references': 'three nearest real registered Sparse views by official pose distance; restoration version count is recorded per target'})


if __name__ == '__main__':
    score_requests(Path(sys.argv[1]))
