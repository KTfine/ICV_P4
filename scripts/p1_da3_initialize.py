#!/usr/bin/env python3
"""Frozen DA3 GIANT-1.1 train-RGB initializer for the Part 1 comparison.

Run only through scripts/run_gpu.sh. This adapter does not download assets,
silently change input frames, retry inference, refine cameras, or invoke DA3's exporter.
The explicit --smoke-frames 3 option is labelled separately from full-view runs.
--pose-decoder ray is a separately labelled single-variable camera-decoder variant.
It emits the same cameras.json / points.ply interface as p1_initialize.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from p1_colmap_io import (normalize_scene_gauge, unproject_selected,
                          w2c_to_c2w, write_colmap_text, write_ply)
from p1_geometry import validate_camera
from p1_initialize import save_json, spatial_samples, train_frames
from p1_train_support import (project_path, require_single_gpu_environment,
                               validate_split_content)

METHOD = "da3"
MODEL_REPO = "depth-anything/DA3-GIANT-1.1"
SOURCE_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
CHECKPOINT_REVISION = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"
SETTINGS = {"process_res": 504, "process_res_method": "upper_bound_resize",
            "ref_view_strategy": "middle", "use_ray_pose": False, "infer_gs": False,
            "seed": 42, "max_points": 100000, "confidence_drop": 0.2,
            "preprocessing_workers": 4, "cpu_threads": 4,
            "pose_optimization": False, "bundle_adjustment": False}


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
    if not path.is_relative_to(root):
        raise ValueError(f"{label} is outside the project")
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


def verify_assets(root, source, checkpoint, lock_path):
    lock_path = independent_file(root, lock_path, "DA3 asset lock")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if (lock.get("repo") != MODEL_REPO or lock.get("revision") != CHECKPOINT_REVISION
            or lock.get("source_commit") != SOURCE_COMMIT):
        raise ValueError("DA3 asset lock does not identify the frozen GIANT-1.1 source/weights")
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
    records = lock.get("files")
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
        "asset_lock": str(lock_path), "asset_lock_sha256": digest(lock_path)}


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


def validate_smoke_output(root, output, smoke_frames):
    if smoke_frames not in (0, 3):
        raise ValueError("DA3 smoke input count must be zero (full sequence) or three")
    relative = Path(output).relative_to(root)
    if smoke_frames and "smoke" not in relative.as_posix().lower():
        raise ValueError("DA3 smoke outputs require a separate project-relative path containing 'smoke'")
    return bool(smoke_frames)


def decoder_settings(root, output, pose_decoder):
    if pose_decoder not in ("camera", "ray"):
        raise ValueError("Unknown DA3 pose decoder")
    relative = Path(output).relative_to(root)
    if pose_decoder == "ray" and "ray" not in relative.as_posix().lower():
        raise ValueError("DA3 ray decoding requires a separate project-relative output path containing 'ray'")
    return {**SETTINGS, "use_ray_pose": pose_decoder == "ray"}


def array_fingerprint_and_stats(value, sample_limit=65536):
    """Hash raw C-order bytes and summarize arrays with at most one frame copy.

    Exact finite-value moments/counts are streamed by frame. Quantiles use a
    deterministic global stride and are labelled as samples, not exact values.
    This never changes the raw model outputs or saves their dense arrays.
    """
    array = np.asarray(value)
    if array.ndim < 1 or not array.size or array.dtype.kind not in "fiu":
        raise ValueError("Prediction fingerprint requires a nonempty numeric array")
    if sample_limit < 1:
        raise ValueError("Prediction fingerprint sample limit must be positive")
    checksum = hashlib.sha256()
    finite_count = positive_count = nan_count = inf_count = 0
    total = squared_total = 0.0
    minimum, maximum = float("inf"), float("-inf")
    stride = max(1, (array.size + sample_limit - 1) // sample_limit)
    offset, samples = 0, []
    for frame in array:
        contiguous = np.ascontiguousarray(frame)
        checksum.update(memoryview(contiguous).cast("B"))
        flat = contiguous.reshape(-1)
        finite = flat[np.isfinite(flat)].astype(np.float64, copy=False)
        finite_count += len(finite)
        positive_count += int(np.count_nonzero(finite > 0))
        nan_count += int(np.count_nonzero(np.isnan(flat)))
        inf_count += int(np.count_nonzero(np.isinf(flat)))
        if len(finite):
            total += float(finite.sum())
            squared_total += float(np.dot(finite, finite))
            minimum, maximum = min(minimum, float(finite.min())), max(maximum, float(finite.max()))
        selected = flat[(-offset) % stride::stride]
        samples.append(selected[np.isfinite(selected)].copy())
        offset += len(flat)
    sample = np.concatenate(samples)
    mean = total / finite_count if finite_count else None
    std = np.sqrt(max(0.0, squared_total / finite_count - mean * mean)) if finite_count else None
    return {"shape": list(array.shape), "dtype": array.dtype.str,
            "sha256_c_order_bytes": checksum.hexdigest(), "byte_count": int(array.nbytes),
            "element_count": int(array.size), "finite_count": finite_count,
            "positive_finite_count": positive_count, "nan_count": nan_count, "inf_count": inf_count,
            "min": minimum if finite_count else None, "max": maximum if finite_count else None,
            "mean": mean, "std": float(std) if std is not None else None,
            "sampled_quantiles": {"sampling": "uniform global flat-index stride; finite samples only",
                "stride": stride, "sample_count": len(sample),
                "probabilities": [.01, .5, .99],
                "values": np.quantile(sample, [.01, .5, .99]).tolist() if len(sample) else None}}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("P4_ROOT", ".")))
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-lock", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("external/depth-anything-3"))
    parser.add_argument("--pose-decoder", choices=("camera", "ray"), default="camera",
                        help="Single-variable decoder choice; ray requires a separately labelled output path")
    parser.add_argument("--ref-view-strategy", choices=("middle", "saddle_balanced"), default="middle",
                        help="Keep middle for the course video recipe; saddle_balanced is the official general-photo strategy")
    parser.add_argument("--smoke-frames", type=int, choices=(0, 3), default=0,
                        help="Use the first three training frames only for a separately labelled interface check")
    return parser.parse_args(argv)


def main(argv=None):
    wall_begin = time.perf_counter()
    pipeline_begin = None
    pipeline_end = None
    args = parse_args(argv)
    require_single_gpu_environment()
    root = args.root.absolute()
    if root.resolve() != root or root != Path(os.environ["P4_ROOT"]).resolve():
        raise ValueError("DA3 root must be the activated new project, without symlink redirection")
    output = checked(root, args.output, "DA3 output", must_exist=False)
    is_smoke = validate_smoke_output(root, output, args.smoke_frames)
    settings = decoder_settings(root, output, args.pose_decoder)
    settings["ref_view_strategy"] = args.ref_view_strategy
    variant = "ray_pose" if settings["use_ray_pose"] else "camera_pose"
    # Even a previous failed output is retained. Resuming/retrying is an explicit
    # new decision, never a hidden continuation of this fixed main experiment.
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "status": "running", "method": METHOD,
              "model_repo": MODEL_REPO, "pid": os.getpid(), "smoke": is_smoke,
              "variant": variant, "pose_decoder": args.pose_decoder,
              "seed": settings["seed"], "config": {**settings, "smoke_frames": args.smoke_frames},
              "timing_seconds": {"total": None, "preflight_and_staging": None, "wall_total": None},
              "timing_scope": {
                  "total": "Model loading starts through inference, filtering, scene normalization and camera/point export; excludes preflight/staging.",
                  "preflight_and_staging": "Initializer entry until model loading: input integrity checks, source/weight hash verification, image copies, imports and device setup.",
                  "wall_total": "Initializer entry through postflight diagnostic completion, or failure; includes preflight/staging, pipeline and diagnostic time.",
                  "postflight_prediction_fingerprint": "Read-only raw depth/confidence hashes and statistics, after export; excluded from total and included in wall_total.",
                  "asset_verification_and_copy_training_images": "Separate components already included in preflight_and_staging; do not add them again.",
                  "gpu_guard_wait_included": False,
                  "failure": "total is null if failure occurs before model loading; otherwise it is elapsed pipeline time at failure."},
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "reference_poses_used_for_initialization": False,
              "reference_intrinsics_used_for_initialization": False}
    save_json(output / "status.json", report)
    try:
        if (root / "configs/resource-migration.pending").exists():
            raise RuntimeError("Resource migration is pending")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "4"
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        manifest_path = checked(root, args.scene, "scene manifest")
        scene = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_split_content(scene["frames"], project_root=root, split_protocol=scene.get("split_protocol"))
        frames = train_frames(scene, root, limit=args.smoke_frames)
        report.update(scene=scene["scene"], input_manifest=str(manifest_path),
                      input_manifest_sha256=digest(manifest_path),
                      input_names=[frame["name"] for frame in frames], num_input_images=len(frames),
                      full_training_input_count=sum(frame["split"] == "train" for frame in scene["frames"]),
                      input_selection="first three training frames, interface smoke only" if is_smoke else "all training frames")
        asset_begin = time.perf_counter()
        source, checkpoint, source_record = verify_assets(root, args.source, args.checkpoint, args.checkpoint_lock)
        report["source"] = source_record
        report["timing_seconds"]["asset_verification"] = time.perf_counter() - asset_begin
        copy_begin = time.perf_counter()
        copy_training_images(root, frames, output)
        report["timing_seconds"]["copy_training_images"] = time.perf_counter() - copy_begin
        save_json(output / "status.json", report)
        sys.path.insert(0, str(source / "src"))
        import cv2
        import torch
        import depth_anything_3.api as da3_api
        expected_api = checked(root, source / "src/depth_anything_3/api.py", "DA3 API module")
        if Path(da3_api.__file__).resolve() != expected_api:
            raise RuntimeError("Imported DA3 API does not belong to the pinned project source")
        DepthAnything3 = da3_api.DepthAnything3
        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        random.seed(SETTINGS["seed"])
        np.random.seed(SETTINGS["seed"])
        torch.manual_seed(SETTINGS["seed"])
        torch.cuda.manual_seed_all(SETTINGS["seed"])
        if torch.cuda.device_count() != 1:
            raise RuntimeError("DA3 requires exactly one guarded visible GPU")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        report["source"].update(torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
        report["inference_precision"] = {
            "official_autocast_dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
            "depth_camera_heads": "float32 per pinned upstream implementation",
            "weights_manually_cast": False}
        print(json.dumps({"phase": "load_model", "model": MODEL_REPO}), flush=True)
        pipeline_begin = load_begin = time.perf_counter()
        report["timing_seconds"]["preflight_and_staging"] = pipeline_begin - wall_begin
        model = DepthAnything3.from_pretrained(str(checkpoint), strict=True).eval().to("cuda")
        if model.model_name != "da3-giant":
            raise ValueError(f"Unexpected loaded DA3 architecture: {model.model_name}")
        report["loaded_model"] = {"model_name": model.model_name,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "strict_checkpoint_loading": True}
        processor = FourWorkerInputProcessor(model.input_processor, torch.set_num_threads)
        model.input_processor = processor
        torch.cuda.synchronize()
        report["timing_seconds"]["load_model"] = time.perf_counter() - load_begin
        print(json.dumps({"phase": "forward", "num_images": len(frames), "variant": variant, "settings": settings}), flush=True)
        inference_begin = time.perf_counter()
        with torch.inference_mode():
            prediction = model.inference(
                image=[frame["image_path"] for frame in frames],
                extrinsics=None, intrinsics=None,
                process_res=settings["process_res"], process_res_method=settings["process_res_method"],
                ref_view_strategy=settings["ref_view_strategy"],
                use_ray_pose=settings["use_ray_pose"], infer_gs=settings["infer_gs"],
                export_dir=None)
        torch.cuda.synchronize()
        report["timing_seconds"]["inference"] = time.perf_counter() - inference_begin
        report["inference_breakdown_seconds"] = {"preprocessing_included_in_inference": processor.elapsed_seconds}
        report["peak_torch_memory_bytes"] = {"allocated": torch.cuda.max_memory_allocated(),
                                              "reserved": torch.cuda.max_memory_reserved()}
        del model
        torch.cuda.empty_cache()
        geometry_begin = time.perf_counter()
        cameras, xyz, rgb, filtering = prediction_to_geometry(frames, prediction,
            max_points=settings["max_points"], confidence_drop=settings["confidence_drop"], seed=settings["seed"])
        raw_depth, raw_confidence = prediction.depth, prediction.conf
        del prediction
        cameras, xyz, normalization = normalize_scene_gauge(cameras, xyz, target_extent=10.0)
        report["filtering"] = filtering
        report["scene_normalization"] = normalization
        report["timing_seconds"]["filter_unproject_normalize"] = time.perf_counter() - geometry_begin
        report.update(num_registered_images=len(cameras), registration_rate=1.0,
                      missing_images=[], num_initial_points=len(xyz))
        export_begin = time.perf_counter()
        write_ply(output / "points.ply", xyz, rgb)
        write_colmap_text(output / "sparse/0", cameras, xyz, rgb)
        save_json(output / "cameras.json", {"schema_version": 1, "scene": scene["scene"],
            "method": METHOD, "model_repo": MODEL_REPO, "smoke": is_smoke,
            "variant": variant, "pose_decoder": args.pose_decoder,
            "coordinate_convention": "OpenCV c2w; x right y down z forward",
            "cameras": cameras, "missing_images": [], "scene_normalization": normalization})
        pipeline_end = time.perf_counter()
        report["timing_seconds"]["export"] = pipeline_end - export_begin
        report["timing_seconds"]["total"] = pipeline_end - pipeline_begin
        report["raw_prediction"] = {"depth": array_fingerprint_and_stats(raw_depth),
                                    "conf": array_fingerprint_and_stats(raw_confidence)}
        del raw_depth, raw_confidence
        finished = time.perf_counter()
        report["timing_seconds"]["postflight_prediction_fingerprint"] = finished - pipeline_end
        report["timing_seconds"]["wall_total"] = finished - wall_begin
        report["status"] = "complete"
        report["geometry_validation"] = {
            "status": "structural_checks_passed", "all_training_cameras_present": True,
            "finite_valid_cameras_and_sampled_points": True,
            "note": "Structural validity is not evidence of accurate reconstruction. Review geometry before 3DGS."}
        save_json(output / "status.json", report)
        print(json.dumps({"phase": "complete", "scene": scene["scene"], "method": METHOD,
                          "variant": variant, "smoke": is_smoke, "num_images": len(cameras), "num_points": len(xyz),
                          "seconds": report["timing_seconds"]["total"]}), flush=True)
    except BaseException as error:
        report.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        failed_at = time.perf_counter()
        report["timing_seconds"]["wall_total"] = failed_at - wall_begin
        report["timing_seconds"]["total"] = None if pipeline_begin is None else (
            pipeline_end - pipeline_begin if pipeline_end is not None else failed_at - pipeline_begin)
        report["timing_seconds"]["preflight_and_staging"] = (
            failed_at - wall_begin if pipeline_begin is None else pipeline_begin - wall_begin)
        save_json(output / "status.json", report)
        raise


if __name__ == "__main__":
    main()
