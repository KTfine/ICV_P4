#!/usr/bin/env python3
"""Official DA3 GIANT ray-pose inference and camera/point export helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from contextlib import contextmanager

import numpy as np

from Part1.Tools.data.colmap_io import unproject_selected, w2c_to_c2w
from Part1.Tools.data.geometry import validate_camera
from Part1.Tools.models.initialization.base import spatial_samples
from Part1.Tools.models.support import project_path

METHOD = "da3"
MODEL_REPO = "depth-anything/DA3-GIANT-1.1"
SOURCE_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
CHECKPOINT_REVISION = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"
SETTINGS = {"process_res": 504, "process_res_method": "upper_bound_resize",
            "ref_view_strategy": "middle", "use_ray_pose": True, "infer_gs": False,
            "seed": 42, "max_points": 100000, "confidence_drop": 0.2,
            "preprocessing_workers": 4, "cpu_threads": 4,
            "pose_optimization": False, "bundle_adjustment": False}


@contextmanager
def inference_memory(model, image_count, torch):
    """Keep identical full-sequence computation on smaller GPUs by moving weights.

    Only transformer weight residency and redundant autocast caches change.
    All images still participate in the original global attention; precision,
    activations, resolution and model parameters are unchanged.
    """
    enabled = image_count >= 128 and torch.cuda.get_device_properties(0).total_memory < 32 * 2**30
    policy = {'mode': 'sequential_transformer_weight_offload' if enabled else 'resident_gpu',
              'input_views': image_count, 'precision_changed': False, 'view_chunking': False}
    handles = []
    def load(block, inputs):
        block.to('cuda')
    def release(block, inputs, output):
        block.to('cpu')
        torch.clear_autocast_cache()
    try:
        if enabled:
            for block in model.model.backbone.pretrained.blocks:
                block.to('cpu')
                handles.extend((block.register_forward_pre_hook(load), block.register_forward_hook(release)))
            torch.cuda.empty_cache()
        yield policy
    finally:
        for handle in handles:
            handle.remove()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checked(root, path, label, *, must_exist=True):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    return project_path(path, label, root=root, must_exist=must_exist)


def independent_file(root, path, label):
    """Weights and image copies must be actual independent files, not links."""
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = Path(os.path.abspath(path))
    from Part1.Tools.configs.paths import PART1_RUNTIME
    if path.is_relative_to(PART1_RUNTIME.absolute()):
        root=PART1_RUNTIME.absolute()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} is outside the project/runtime roots")
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError(f"{label} must not use symlinks: {current}")
        if current == current.parent:
            raise ValueError(f"{label} is outside the project")
        current = current.parent
    value = checked(root, path, label)
    if not value.is_file() or value.stat().st_nlink != 1:
        raise ValueError(f"{label} must be an independent regular file: {value}")
    return value


def verify_assets(root, source, checkpoint):
    from Part1.Tools.configs.assets import pretrained_assets
    records=[a for a in pretrained_assets() if a['repo']==MODEL_REPO]
    if any(a['revision']!=CHECKPOINT_REVISION for a in records):
        raise ValueError('DA3 model revision mismatch.')
    source = checked(root, source, "DA3 source")
    checkpoint = checked(root, checkpoint, "DA3 checkpoint directory")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f"DA3 source commit mismatch: {commit}")
    # An edited tracked file would no longer be the pinned implementation.
    changed = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True)
    if changed.strip():
        raise ValueError("DA3 tracked source has local modifications")
    tracked = subprocess.check_output(["git", "-C", str(source), "ls-files", "--stage", "-z"]).decode().split("\0")
    source_files, gitlinks = {}, {}
    for entry in filter(None, tracked):
        metadata, name = entry.split("\t", 1)
        mode, object_id, stage = metadata.split()
        if stage != "0":
            raise ValueError("DA3 source contains an unresolved index entry")
        if mode == "160000":
            # Streaming-only submodule is not imported by this full-view API.
            # Record its pinned gitlink without fetching or reading it.
            gitlinks[name] = object_id
            continue
        if mode not in {"100644", "100755"}:
            raise ValueError(f"DA3 source file has unsupported Git mode: {mode} {name}")
        path = independent_file(root, source / name, "DA3 source file")
        source_files[name] = digest(path)
    if not isinstance(records, list) or {item.get("file") for item in records} != {"config.json", "model.safetensors"} or len(records) != 2:
        raise ValueError("DA3 lock must contain exactly config.json and model.safetensors")
    verified = []
    for item in records:
        path = independent_file(root, checkpoint / item["file"], "DA3 checkpoint file")
        size, actual = path.stat().st_size, digest(path)
        if size != item.get("size_bytes") or actual != item.get("sha256"):
            raise ValueError(f"DA3 checkpoint hash/size mismatch: {item['file']}")
        verified.append({"file": item["file"], "path": str(path), "size_bytes": size, "sha256": actual})
    return source, checkpoint, {
        "repo": MODEL_REPO, "revision": CHECKPOINT_REVISION, "commit": commit,
        "source_path": str(source), "tracked_file_sha256": source_files,
        "unused_submodule_gitlinks": gitlinks,
        "checkpoint": str(checkpoint), "checkpoint_files": verified,
        "asset_specification": "Part1.Tools.configs.assets"}


def expected_processed_size(width, height):
    """Pinned upper-bound loader: scale longest edge to 504, round to patch14."""
    if width < 1 or height < 1:
        raise ValueError("Non-positive native image dimensions")
    longest = max(width, height)
    resized = [int(round(value * SETTINGS["process_res"] / longest)) for value in (width, height)]
    return tuple(max(14, int(np.floor(value / 14 + .5)) * 14) for value in resized)


def camera_from_prediction(frame, intrinsic, extrinsic, net_width, net_height):
    expected = expected_processed_size(frame["width"], frame["height"])
    if expected != (net_width, net_height):
        raise ValueError(f"DA3 processed dimensions differ from frozen loader: {expected} != {(net_width, net_height)}")
    K = np.asarray(intrinsic, dtype=np.float64)
    c2w = w2c_to_c2w(extrinsic)
    validate_camera(K, c2w)
    # The frozen upper-bound resize has no crop/padding for equal-size inputs.
    A = np.diag([net_width / frame["width"], net_height / frame["height"], 1.0])
    native_K = np.linalg.inv(A) @ K
    validate_camera(native_K, c2w)
    if abs(native_K[0, 1]) > 1e-8 or abs(native_K[1, 0]) > 1e-8:
        raise ValueError("DA3 skewed intrinsics are unsupported by the shared 3DGS renderer")
    return {"name": frame["name"], "width": frame["width"], "height": frame["height"],
            "K": native_K.tolist(), "c2w": c2w.tolist()}, A


def prediction_to_geometry(frames, prediction, *, max_points=100000, confidence_drop=.2, seed=42):
    """Convert native DA3 arrays without leaking reference cameras or pixels.

    Depth is camera-z; extrinsics are OpenCV world-to-camera. Retain only valid
    depth/confidence pixels, then use the existing per-frame spatial sampler.
    """
    depth = np.asarray(prediction.depth)
    confidence = np.asarray(prediction.conf)
    intrinsic = np.asarray(prediction.intrinsics)
    extrinsic = np.asarray(prediction.extrinsics)
    images = np.asarray(prediction.processed_images)
    count = len(frames)
    if count < 3 or max_points < count or not 0 <= confidence_drop < 1:
        raise ValueError("Invalid camera count, point budget or confidence quantile")
    if depth.ndim != 3 or depth.shape[0] != count or confidence.shape != depth.shape:
        raise ValueError("DA3 must return one depth/confidence grid for every training image")
    _, height, width = depth.shape
    if images.shape != (count, height, width, 3) or images.dtype != np.uint8:
        raise ValueError("DA3 processed RGB must be uint8 NHW3 on the depth grid")
    if intrinsic.shape != (count, 3, 3) or extrinsic.shape not in ((count, 3, 4), (count, 4, 4)):
        raise ValueError("DA3 camera arrays do not cover the ordered training inputs")
    cameras, points, colors, thresholds, counts, transforms = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    per_frame, extra = divmod(max_points, count)
    for index, frame in enumerate(frames):
        camera, A = camera_from_prediction(frame, intrinsic[index], extrinsic[index], width, height)
        cameras.append(camera)
        transforms.append(A.tolist())
        valid = np.isfinite(depth[index]) & (depth[index] > 0) & np.isfinite(confidence[index])
        if not valid.any():
            raise ValueError(f"No valid DA3 depth/confidence: {frame['name']}")
        threshold = float(np.quantile(confidence[index][valid], confidence_drop))
        valid &= confidence[index] >= threshold
        ys, xs = spatial_samples(valid, per_frame + int(index < extra), rng)
        xyz = unproject_selected(depth[index], intrinsic[index], np.asarray(camera["c2w"]), ys, xs)
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"Nonfinite/empty DA3 point samples: {frame['name']}")
        points.append(xyz)
        colors.append(images[index, ys, xs])
        thresholds.append(threshold)
        counts.append(int(valid.sum()))
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    if len(xyz) > max_points:
        raise ValueError("DA3 spatial sampling exceeded the common point budget")
    return cameras, xyz, rgb, {
        "network_width": width, "network_height": height,
        "original_to_network": transforms, "drop_confidence_quantile": confidence_drop,
        "per_frame_thresholds": thresholds, "valid_pixels_per_frame": counts,
        "sampled_points_per_frame": [len(value) for value in points],
        "sampling": "equal per-frame budgets with spatial tile coverage then random fill",
        "maximum_points": max_points, "additional_sky_mask": False,
        "official_exporter_used": False}


class FourWorkerInputProcessor:
    """Bound the upstream processor's otherwise implicit eight-worker default."""
    def __init__(self, processor, set_torch_threads):
        self.processor = processor
        self.set_torch_threads = set_torch_threads
        self.elapsed_seconds = 0.0

    def __call__(self, *args, **kwargs):
        kwargs["num_workers"] = SETTINGS["preprocessing_workers"]
        self.set_torch_threads(1)
        begin = time.perf_counter()
        try:
            return self.processor(*args, **kwargs)
        finally:
            self.elapsed_seconds += time.perf_counter() - begin
            self.set_torch_threads(SETTINGS["cpu_threads"])


def copy_training_images(root, frames, output):
    directory = output / "images"
    directory.mkdir(exist_ok=False)
    for frame in frames:
        source = independent_file(root, frame["image_path"], "training RGB")
        destination = directory / frame["name"]
        shutil.copyfile(source, destination)
        independent_file(root, destination, "training RGB copy")
        if digest(destination) != digest(source):
            raise ValueError(f"Training image copy verification failed: {frame['name']}")
