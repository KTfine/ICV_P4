"""Training-camera interpolation, depth reprojection and bidirectional fusion."""
import numpy as np

def interpolate_camera(a, b, fraction):
    from scipy.spatial.transform import Rotation, Slerp
    rotation = Slerp([0, 1], Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]])))([fraction]).as_matrix()[0]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rotation
    pose[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
    return pose

def projection_support(target_depth, target, reference, reference_depth, occlusion_tolerance=0.1, *, return_relative=False):
    """Target-grid visibility and Eq. 5 depth agreement in one camera frame."""
    import cv2
    h, w = target_depth.shape
    y, x = np.mgrid[:h, :w]
    pixels = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    xyz = (pixels @ np.linalg.inv(target["K"]).T) * target_depth.reshape(-1, 1)
    transform = np.linalg.inv(reference["c2w"]) @ target["c2w"]
    xyz_ref = xyz @ transform[:3, :3].T + transform[:3, 3]
    projected = xyz_ref @ reference["K"].T
    uv = (projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)).reshape(h, w, 2).astype(np.float32)
    sampled = cv2.remap(reference_depth.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    z = xyz_ref[:, 2].reshape(h, w)
    valid = ((target_depth > 0) & (z > 0) & (sampled > 0) & np.isfinite(sampled)
             & (uv[..., 0] >= 0) & (uv[..., 0] <= reference["width"] - 1)
             & (uv[..., 1] >= 0) & (uv[..., 1] <= reference["height"] - 1))
    relative = np.abs(z - sampled) / np.maximum((z + sampled) / 2, 1e-8)
    # Reject surfaces behind the reference depth (occlusion), with a fixed
    # 10% depth tolerance. This implementation detail is logged explicitly.
    valid &= z <= sampled * (1 + occlusion_tolerance)
    translation = np.linalg.norm(transform[:3, 3])
    confidence = valid.astype(np.float32) * np.exp(-relative) * np.exp(-translation)
    if return_relative:
        return confidence.astype(np.float32), uv, relative
    return confidence.astype(np.float32), uv

def fuse(render, restored_a, restored_b, score_a, score_b):
    denominator = score_a + score_b
    valid = denominator > 1e-8
    wa = np.divide(score_a, denominator, out=np.zeros_like(score_a), where=valid)
    wb = np.divide(score_b, denominator, out=np.zeros_like(score_b), where=valid)
    result = render + wa[..., None] * (restored_a - render) + wb[..., None] * (restored_b - render)
    return np.clip(result, 0, 1).astype(np.float32), valid


def additional_reference(target_depth, target, views, tolerance):
    """Choose a third training reference by visible target coverage, then ID.

    The interpolation pair and the two BRPO verification references stay fixed.
    No held-out camera or RGB data participate in this choice.
    """
    eligible = []
    excluded = set(target['reference_ids']) | set(target.get('excluded_reference_ids', []))
    for view in views:
        if view['id'] in excluded:
            continue
        score, _ = projection_support(target_depth, target, view, view['depth'], tolerance)
        fraction = float((score > 0).mean())
        if fraction > 0:
            eligible.append((fraction, view['id'], view, score))
    if not eligible:
        return None
    fraction, _, view, score = sorted(eligible, key=lambda x: (-x[0], x[1]))[0]
    return view, score, fraction

def fundamental_matrix(target, reference):
    relative = np.linalg.inv(reference["c2w"]) @ target["c2w"]
    x, y, z = relative[:3, 3]
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.linalg.inv(reference["K"]).T @ cross @ relative[:3, :3] @ np.linalg.inv(target["K"])

def symmetric_epipolar_error(xy_a, xy_b, F):
    a = np.c_[xy_a, np.ones(len(xy_a))]
    b = np.c_[xy_b, np.ones(len(xy_b))]
    line_b, line_a = a @ F.T, b @ F
    numerator = np.abs(np.sum(b * line_b, axis=-1))
    return np.maximum(numerator / np.maximum(np.linalg.norm(line_a[:, :2], axis=-1), 1e-9),
                      numerator / np.maximum(np.linalg.norm(line_b[:, :2], axis=-1), 1e-9))
def reference_at_intrinsics(reference, target):
    """Rectify one reference onto a shared-K image plane, without changing its pose.

    GeoQuery and ArtiFixer accept one K for the reference/target pair. Omega
    predicts a separate K per input, so resample the reference rays explicitly.
    The original reference remains authoritative for geometric support and BRPO.
    """
    import cv2
    import numpy as np
    from PIL import Image
    if (np.allclose(reference['K'], target['K']) and
            (reference['width'], reference['height']) == (target['width'], target['height'])):
        return reference
    h, w = target['height'], target['width']
    y, x = np.mgrid[:h, :w]
    pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
    source = pixels @ (np.asarray(reference['K']) @ np.linalg.inv(target['K'])).T
    mx = (source[..., 0]/source[..., 2]).astype(np.float32)
    my = (source[..., 1]/source[..., 2]).astype(np.float32)
    valid = (mx >= 0) & (my >= 0) & (mx < reference['width']-1) & (my < reference['height']-1)
    rgb = cv2.remap(np.asarray(reference['image']), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    result = {**reference, 'image': Image.fromarray(rgb), 'K': np.asarray(target['K']).copy(),
              'width': w, 'height': h, 'rectified_valid_fraction': float(valid.mean())}
    if 'depth' in reference:
        depth = cv2.remap(reference['depth'], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        result['depth'] = np.where(valid, depth, 0).astype(np.float32)
    return result


from contextlib import contextmanager

@contextmanager
def depth_features(scene):
    """Render sum(alpha*T*z) and sum(alpha*T) through two SH color channels.

    Native invdepth is unnormalized, so its reciprocal is not expected depth.
    This path leaves the baseline RGB/depth interface and CUDA code unchanged.
    """
    import torch
    original = scene._render
    def render(xyz, opacity_raw, f_dc, f_rest, log_scaling, rotation_raw,
               screenspace_points, width, height, f, view_matrix, cam_centre, bg):
        z = (xyz @ view_matrix[:3, :3] + view_matrix[3, :3])[:, 2]
        colors = torch.stack([z, torch.ones_like(z), torch.zeros_like(z)], -1)
        dc = ((colors - .5) / .28209479177387814).reshape_as(f_dc).contiguous()
        return original(xyz, opacity_raw, dc, torch.zeros_like(f_rest), log_scaling, rotation_raw,
                        screenspace_points, width, height, f, view_matrix, cam_centre,
                        torch.zeros_like(bg))
    scene._render = render
    try:
        yield
    finally:
        scene._render = original
