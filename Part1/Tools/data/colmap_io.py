"""Small, explicit OpenCV camera / COLMAP / PLY interchange helpers for Part 1.

No GPU imports. Coordinates: camera x right, y down, z forward; c2w maps
camera coordinates into world coordinates. COLMAP quaternion order is wxyz.
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def w2c_to_c2w(extrinsic):
    extrinsic = np.asarray(extrinsic, dtype=np.float64)
    if extrinsic.shape == (3, 4):
        extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))
    if extrinsic.shape != (4, 4):
        raise ValueError(f"Bad extrinsic shape: {extrinsic.shape}")
    return np.linalg.inv(extrinsic)


def preprocess_transform(method, width, height, net_width, net_height):
    """Original->network pixel transform for the pinned official loaders.

    VGGT uses width=518 crop mode. Omega416 balanced first center-crops
    aspect ratios outside [0.5,2]. Integer rounding follows official loaders.
    Different image sizes within one scene are deliberately rejected upstream.
    """
    left = top = 0
    crop_w, crop_h = width, height
    if method == "vggt":
        resize_w = 518
        resize_h = round(height * (resize_w / width) / 14) * 14
        top_net = max((resize_h - 518) // 2, 0)
        expected = (resize_w, min(resize_h, 518))
        A = np.array([[resize_w / width, 0, 0],
                      [0, resize_h / height, -top_net], [0, 0, 1.]])
    elif method == "omega":
        if height / width < .5:
            crop_w = min(width, max(1, int(round(height / .5))))
            left = max((width - crop_w) // 2, 0)
        elif height / width > 2:
            crop_h = min(height, max(1, int(round(width * 2))))
            top = max((height - crop_h) // 2, 0)
        tokens = (416 // 16) ** 2
        wp = np.sqrt(tokens / (crop_h / crop_w))
        expected = (max(1, int(np.round(wp))) * 16,
                    max(1, int(np.round(tokens / wp))) * 16)
        sx, sy = net_width / crop_w, net_height / crop_h
        A = np.array([[sx, 0, -sx * left], [0, sy, -sy * top], [0, 0, 1.]])
    else:
        raise ValueError(method)
    if expected != (net_width, net_height):
        raise ValueError(f"Loader shape changed: expected {expected}, got {(net_width, net_height)}")
    return A


def unproject_selected(depth, K, c2w, ys, xs):
    """Depth is camera z (not distance along a normalized ray)."""
    pixels = np.stack((xs, ys, np.ones_like(xs)), axis=-1).astype(np.float64)
    camera = (pixels @ np.linalg.inv(K).T) * depth[ys, xs, None]
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def normalize_scene_gauge(cameras, xyz, target_extent=10.0):
    """Train-prediction-only similarity gauge; preserve every image projection.

    All methods receive the same 3DGS scene extent, preventing arbitrary
    monocular scale from changing the stock rasterizer's fixed near-plane.
    Reference cameras are never used. Input objects are not modified.
    """
    poses = np.asarray([camera["c2w"] for camera in cameras], dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(poses) < 2 or not np.isfinite(poses).all() or not np.isfinite(xyz).all():
        raise ValueError("Scene normalization requires finite points and at least two predicted cameras")
    center = poses[:, :3, 3].mean(axis=0)
    radius = 1.1 * np.linalg.norm(poses[:, :3, 3] - center, axis=1).max()
    if not np.isfinite(radius) or radius <= 1e-12 or target_extent <= 0:
        raise ValueError("Degenerate predicted camera extent; cannot normalize scene gauge")
    scale = float(target_extent / radius)
    transformed = []
    for camera, pose in zip(cameras, poses):
        pose = pose.copy()
        pose[:3, 3] = scale * (pose[:3, 3] - center)
        transformed.append({**camera, "c2w": pose.tolist()})
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    matrix[:3, 3] = -scale * center
    record = {"policy": "predicted_training_camera_centroid_and_1.1_max_radius",
              "source_center": center.tolist(), "source_extent": float(radius),
              "scale": scale, "target_extent": float(target_extent),
              "original_to_normalized": matrix.tolist(), "uses_reference_poses": False}
    return transformed, scale * (xyz - center), record


def write_ply(path, xyz, rgb):
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
        raise ValueError("Expected corresponding Nx3 point and color arrays")
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite point cloud")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = [(c, "<f4") for c in ("x", "y", "z", "nx", "ny", "nz")]
    dtype += [(c, "u1") for c in ("red", "green", "blue")]
    vertices = np.zeros(len(xyz), dtype=dtype)
    for i, c in enumerate(("x", "y", "z")):
        vertices[c] = xyz[:, i]
    for i, c in enumerate(("red", "green", "blue")):
        vertices[c] = rgb[:, i]
    header = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(xyz)}\n"
              + "".join(f"property float {c}\n" for c in ("x", "y", "z", "nx", "ny", "nz"))
              + "".join(f"property uchar {c}\n" for c in ("red", "green", "blue")) + "end_header\n")
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices.tobytes())


def write_colmap_text(directory, cameras, xyz, rgb):
    """Write a rendering initialization, intentionally without fabricated tracks.

    This text export is for the standard 3DGS loader, not subsequent SfM/BA.
    A genuine COLMAP reconstruction is separately retained for method A.
    Input K uses OpenCV integer pixel centers; COLMAP text uses half-integer
    pixel centers, hence +0.5 to the principal point on export.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cameras.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for i, camera in enumerate(cameras, 1):
            K = np.asarray(camera["K"])
            f.write(f"{i} PINHOLE {camera['width']} {camera['height']} "
                    f"{K[0,0]:.17g} {K[1,1]:.17g} {K[0,2]+.5:.17g} {K[1,2]+.5:.17g}\n")
    with (directory / "images.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for i, camera in enumerate(cameras, 1):
            ext = np.linalg.inv(np.asarray(camera["c2w"]))
            xyzw = Rotation.from_matrix(ext[:3, :3]).as_quat()
            vals = np.r_[xyzw[3], xyzw[:3], ext[:3, 3]]
            f.write(f"{i} " + " ".join(f"{x:.17g}" for x in vals)
                    + f" {i} {camera['name']}\n\n")
    with (directory / "points3D.txt").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]; no fabricated observations\n")
        for i, (point, color) in enumerate(zip(xyz, rgb), 1):
            f.write(f"{i} " + " ".join(f"{x:.9g}" for x in point)
                    + " " + " ".join(str(int(v)) for v in color) + " 0\n")
    write_ply(directory / "points3D.ply", xyz, rgb)
