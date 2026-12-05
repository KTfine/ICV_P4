"""Load frozen scoring cameras, fit train-only alignment and build evaluation projections."""
import json
from pathlib import Path
import numpy as np

def load_references(path, dataset, required_ids, *, split):
    import numpy as np
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("dataset") != dataset or value.get("camera_convention") != "opencv_c2w":
        raise ValueError("Reference cameras must declare the dataset and OpenCV C2W convention.")
    if value.get("pose_convention_verified") is not True:
        raise ValueError("Unverified camera conventions cannot produce trustworthy pose/rendering scores.")
    verification = value.get("verification", {})
    if (verification.get("full_train_ids") != split["full_train_ids"]
            or verification.get("partition_sha256") != split['partition_sha256']
            or verification.get("seed") != 42):
        raise ValueError("Reference convention audit belongs to an old split; regenerate it on the current Full training set.")
    if value.get("reference_kind") not in {"proxy", "ground_truth"} or not value.get("units") or not value.get("source"):
        raise ValueError("Reference cameras must declare their source, kind and coordinate units.")
    from Part1.Tools.data.references import validate_scoring_reference
    validate_scoring_reference(value, dataset)
    transform = value.get("reference_transform")
    if not isinstance(transform, dict) or set(transform) != {"undistort", "resize", "crop", "resample"}:
        raise ValueError("Reference cameras require an explicit, complete reference_transform.")
    frames = value.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Reference cameras must contain a frames list.")
    result = {}
    for frame in frames:
        image_id = frame.get("image_id")
        if not isinstance(image_id, str) or image_id in result:
            raise ValueError("Reference camera IDs must be unique strings.")
        c2w = np.asarray(frame.get("c2w"), dtype=float)
        k = np.asarray(frame.get("K"), dtype=float)
        validate_pose(c2w)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError(f"Invalid reference intrinsics: {image_id}")
        if not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8:
            raise ValueError("Only zero-skew pinhole evaluation cameras are supported.")
        if any(type(frame.get(key)) is not int or frame[key] <= 0 for key in ("width", "height")):
            raise ValueError("Reference cameras need positive integer image dimensions.")
        result[image_id] = {**frame, "c2w": c2w, "K": k}
    if not set(required_ids) <= result.keys():
        raise ValueError("Reference cameras must cover every required training and selected held-out image.")
    return value, result


def validate_pose(pose):
    import numpy as np
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Camera poses must be finite 4x4 rigid transforms.")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=2e-4):
        raise ValueError("Camera pose rotation is not proper and orthonormal.")


def align_training_trajectory(estimated, references, ordered_ids):
    import numpy as np
    ids = [image_id for image_id in ordered_ids if image_id in estimated]
    if len(ids) < 3 or set(estimated) - set(ordered_ids):
        raise ValueError("Alignment requires at least three registered training poses and no held-out poses.")
    poses = np.asarray([estimated[image_id] for image_id in ids], dtype=float)
    target = np.asarray([references[image_id]["c2w"] for image_id in ids])
    for pose in poses:
        validate_pose(pose)
    x, y = poses[:, :3, 3], target[:, :3, 3]
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - xm, y - ym
    for centered in (xc, yc):
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[0] < 1e-12 or singular[1] <= singular[0] * 1e-8:
            raise ValueError("Coincident or collinear camera centers make global Sim(3) alignment ambiguous.")
    u, singular, vt = np.linalg.svd(yc.T @ xc / len(ids))
    if singular[1] <= singular[0] * 1e-8:
        raise ValueError("Degenerate cross-covariance prevents global alignment.")
    signs = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = u @ np.diag(signs) @ vt
    scale = float(singular @ signs / (xc * xc).sum() * len(ids))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) alignment needs a positive finite scale.")
    translation = ym - scale * rotation @ xm
    centers = scale * x @ rotation.T + translation
    aligned_rotations = rotation @ poses[:, :3, :3]
    relative = np.swapaxes(target[:, :3, :3], 1, 2) @ aligned_rotations
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {"scale": scale, "rotation": rotation, "translation": translation,
            "ate_rmse": float(np.sqrt(np.mean(np.sum((centers - y)**2, axis=1)))),
            "rotation_error_deg": float(angles.mean()), "registered_ids": ids}


def camera_in_model_coordinates(reference_c2w, alignment):
    import numpy as np
    pose = np.eye(4)
    r, s, t = alignment["rotation"], alignment["scale"], alignment["translation"]
    pose[:3, :3] = r.T @ reference_c2w[:3, :3]
    pose[:3, 3] = r.T @ (reference_c2w[:3, 3] - t) / s
    return np.linalg.inv(pose)


def projection_matrix(intrinsics, width, height, device="cuda"):
    """OpenCV pixel-center pinhole projection, shared by all three renderers."""
    import torch
    k = torch.as_tensor(intrinsics, dtype=torch.float32, device=device)
    near, far = 0.01, 10000.0
    matrix = torch.zeros((4, 4), device=device)
    matrix[0, 0], matrix[1, 1] = 2 * k[0, 0] / width, 2 * k[1, 1] / height
    matrix[0, 2] = (2 * k[0, 2] + 1) / width - 1
    matrix[1, 2] = (2 * k[1, 2] + 1) / height - 1
    matrix[2, 2], matrix[2, 3], matrix[3, 2] = far / (far - near), -far * near / (far - near), 1
    return matrix.T.contiguous()
