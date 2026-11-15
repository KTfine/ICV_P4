#!/usr/bin/env python3
"""Train-only Part 1 initialization. GPU work must launch through run_gpu.sh.

CPU COLMAP requires --colmap-device cpu and CUDA_VISIBLE_DEVICES=.

Examples:
  python scripts/p1_initialize.py --scene data/part1/Re10k-1/scene.json --method colmap
  python scripts/p1_initialize.py --scene data/part1/Re10k-1/scene.json --method vggt
  python scripts/p1_initialize.py --scene data/part1/Re10k-1/scene.json --method omega
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

from p1_colmap_io import (normalize_scene_gauge, preprocess_transform, unproject_selected,
                          w2c_to_c2w, write_colmap_text, write_ply)


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def progress(phase, **details):
    print(json.dumps({"phase": phase, **details}), flush=True)


def git_commit(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def project_path(root, path):
    """Reject external paths and symlinks into old projects before opening files."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Resource must be inside the new project: {path}")
    return resolved


def checkpoint_path(root, method):
    manifest = json.loads(project_path(root, root / "configs/reusable-assets.json").read_text())
    if manifest.get("status") != "verified":
        raise ValueError("Run scripts/p1_setup_assets.py first")
    repo = "facebook/VGGT-1B" if method == "vggt" else "facebook/VGGT-Omega"
    filename = "model.safetensors" if method == "vggt" else "vggt_omega_1b_416_reproduce.pt"
    for item in manifest.get("assets", []):
        if item["repo"] == repo and item["file"] == filename and item.get("verified"):
            path = project_path(root, item["server_path"])
            if path.stat().st_nlink != 1 or path.stat().st_size != item["size_bytes"]:
                raise ValueError("Checkpoint changed after verification")
            return path, item["sha256"]
    raise ValueError(f"Verified checkpoint not found: {repo}/{filename}")


def train_frames(scene, root, limit=0):
    # No reference K/c2w is copied into the inference interface.
    frames = [{"name": f["name"], "image_path": f["image_path"],
               "width": int(f.get("width", scene["width"])),
               "height": int(f.get("height", scene["height"]))}
              for f in scene["frames"] if f["split"] == "train"]
    if limit:
        frames = frames[:limit]
    if len(frames) < 3:
        raise ValueError("At least three training frames required")
    if len({f["name"] for f in frames}) != len(frames):
        raise ValueError("Duplicate input names")
    if len({(f["width"], f["height"]) for f in frames}) != 1:
        raise ValueError("This baseline requires same-size frames within a scene")
    for f in frames:
        source = project_path(root, f["image_path"])
        if Path(f["name"]).name != f["name"] or not source.is_file():
            raise ValueError(f"Bad input frame: {f}")
        f["image_path"] = str(source)
    return frames


def validate_colmap_intrinsics_mode(args):
    """Keep calibration-assisted experiments explicit and separate from baselines."""
    if args.colmap_intrinsics == "known-fixed":
        if args.method != "colmap":
            raise ValueError("--colmap-intrinsics known-fixed applies only to COLMAP")
        if args.output is None:
            raise ValueError("Known-fixed intrinsics require an explicit separate --output")
        if args.resume:
            raise ValueError("Known-fixed intrinsics require a fresh database; --resume is not supported")


def calibrated_train_frames(scene, frames):
    """Attach only processed-image calibration, never reference poses or held-out K.

    The ordinary train_frames interface stays calibration-free. This additional
    interface is called only for the explicit known-fixed auxiliary experiment.
    """
    records = {f["name"]: f for f in scene["frames"] if f["split"] == "train"}
    shared_K = None
    result = []
    for frame in frames:
        record = records[frame["name"]]
        available = [np.asarray(record[key], dtype=np.float64)
                     for key in ("K", "K_ref") if key in record]
        if not available:
            raise ValueError(f"Missing processed-image calibration: {frame['name']}")
        K = available[0]
        if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0., 0., 1.], rtol=0, atol=1e-10)
                or abs(K[0, 1]) > 1e-10 or abs(K[1, 0]) > 1e-10):
            raise ValueError(f"Invalid pinhole calibration: {frame['name']}")
        if any(other.shape != (3, 3) or not np.allclose(K, other, rtol=0, atol=1e-8)
               for other in available[1:]):
            raise ValueError(f"Processed K and K_ref disagree: {frame['name']}")
        if shared_K is not None and not np.allclose(K, shared_K, rtol=0, atol=1e-8):
            raise ValueError("Shared COLMAP camera requires identical training intrinsics")
        output_K = scene.get("preprocessing", {}).get("K_output")
        if output_K is not None and not np.allclose(K, np.asarray(output_K), rtol=0, atol=1e-8):
            raise ValueError("Training intrinsics disagree with preprocessing K_output")
        shared_K = K
        result.append({**frame, "calibrated_K": K.tolist()})
    return result


def colmap_intrinsic_parameters(args, frames):
    """Return reader parameters and provenance; estimate preserves original values."""
    w, h = frames[0]["width"], frames[0]["height"]
    if args.colmap_intrinsics == "estimate":
        focal = 1.2 * max(w, h)
        params = (f"{focal},{w / 2},{h / 2}" if args.colmap_camera_model == "SIMPLE_PINHOLE"
                  else f"{focal},{focal},{w / 2},{h / 2}")
        return params, {"mode": "estimate", "comparison_role": "main_rgb_baseline",
                        "source": "generic 1.2*max(width,height) focal; image-center principal point",
                        "reference_intrinsics_used": False, "reference_poses_used": False}
    K = np.asarray(frames[0]["calibrated_K"], dtype=np.float64)
    if args.colmap_camera_model == "SIMPLE_PINHOLE":
        if not np.isclose(K[0, 0], K[1, 1], rtol=0, atol=1e-8):
            raise ValueError("Known fx and fy differ; explicitly select --colmap-camera-model PINHOLE")
        params = [K[0, 0], K[0, 2] + .5, K[1, 2] + .5]
    else:
        params = [K[0, 0], K[1, 1], K[0, 2] + .5, K[1, 2] + .5]
    return ",".join(str(float(v)) for v in params), {
        "mode": "known-fixed", "comparison_role": "auxiliary_calibration_assisted",
        "source": "input manifest training frames K/K_ref, checked against preprocessing K_output",
        "reference_intrinsics_used": True, "reference_poses_used": False,
        "K_opencv": K.tolist(), "pixel_conversion": "OpenCV -> COLMAP: cx+=0.5, cy+=0.5",
        "refine_focal_length": False, "refine_principal_point": False, "refine_extra_params": False}


def configure_intrinsic_refinement(mapping, mode):
    mapping.ba_refine_focal_length = mode == "estimate"
    mapping.ba_refine_principal_point = False
    mapping.ba_refine_extra_params = False
    if mode == "known-fixed":
        # COLMAP 4.2.1 IncrementalPipelineOptions::Mapper propagates ba_refine_*
        # to these options. Set both explicitly so saved options also describe
        # the effective absolute-pose behavior; keep estimate serialization as before.
        mapping.mapper.abs_pose_refine_focal_length = False
        mapping.mapper.abs_pose_refine_extra_params = False


def validate_colmap_initial_pair(args, frames):
    """An optional controlled start may name training images only."""
    names = args.colmap_init_images
    if names is None:
        return None
    if args.method != "colmap":
        raise ValueError("--colmap-init-images applies only to COLMAP")
    train_names = {frame["name"] for frame in frames}
    if len(names) != 2 or names[0] == names[1] or any(name not in train_names for name in names):
        raise ValueError("Initial pair must name two different training images")
    return names


def configure_colmap_initial_pair(pycolmap, database, mapping, args, frames):
    """Resolve explicit names in the finished matching DB, never guess image IDs."""
    names = validate_colmap_initial_pair(args, frames)
    if names is None:
        return {"selection": "automatic", "reference_poses_used": False}
    with pycolmap.Database.open(str(database)) as db:
        images = db.read_all_images()
    ids_by_name = {}
    for image in images:
        if image.name in ids_by_name:
            raise ValueError(f"Duplicate database image name: {image.name}")
        ids_by_name[image.name] = int(image.image_id)
    if any(name not in ids_by_name for name in names):
        raise ValueError("Requested initial pair is missing from the matched database")
    ids = [ids_by_name[name] for name in names]
    if ids[0] == ids[1] or min(ids) < 0:
        raise ValueError("Invalid database IDs for the requested initial pair")
    mapping.init_image_id1, mapping.init_image_id2 = ids
    return {"selection": "explicit_training_image_pair", "requested_names": list(names),
            "database_image_ids": ids, "reference_poses_used": False,
            "note": "Only the start image identities are fixed; poses remain image-estimated. Confirm actual accepted initialization in mapper logs."}


def make_train_images(frames, output, root):
    directory = project_path(root, output / "images")
    directory.mkdir(exist_ok=True)
    expected = {f["name"] for f in frames}
    if set(p.name for p in directory.iterdir()) - expected:
        raise ValueError("Unexpected images in output; refusing potential split leakage")
    for frame in frames:
        link = directory / frame["name"]
        source = project_path(root, frame["image_path"])
        project_path(root, link)
        if link.exists():
            if link.resolve() != source:
                raise ValueError(f"Existing image has different source: {link}")
        else:
            link.symlink_to(source)
    return directory


def endpoint_pairs(frames, count):
    if count < 0 or 2 * count > len(frames):
        raise ValueError("Loop endpoint count must fit two nonoverlapping training subsets")
    if count == 0:
        return []
    return [(a["name"], b["name"]) for a in frames[:count] for b in frames[-count:]]


def validate_compute_environment(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.method == "colmap" and args.colmap_device == "cpu":
        if visible:
            raise RuntimeError("CPU COLMAP requires CUDA_VISIBLE_DEVICES= (no exposed GPU)")
    elif not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Launch GPU work through scripts/run_gpu.sh; exactly one GPU UUID must be exposed")
    return visible


def validate_colmap_matching_mode(args):
    """Keep exhaustive matching distinct from temporal/extra-pair policies."""
    mode = getattr(args, "colmap_matching", "sequential")
    if mode not in {"sequential", "exhaustive"}:
        raise ValueError(f"Unknown COLMAP matching mode: {mode}")
    if mode == "exhaustive":
        if args.method != "colmap":
            raise ValueError("--colmap-matching exhaustive applies only to COLMAP")
        if args.quadratic_overlap or args.loop_endpoints or args.extra_pairs is not None:
            raise ValueError("Exhaustive matching cannot combine with --quadratic-overlap, --loop-endpoints or --extra-pairs")
        if args.overlap != 10:
            raise ValueError("--overlap is only used by sequential matching; omit it for exhaustive matching")
    return mode


def colmap_frontend_options(pycolmap, args, width, height):
    """Configure the validated 4.2 API without changing other scenes' defaults.

    3.12 uses different feature/matching bindings and has no mapper runtime cap;
    do not silently claim a compatible replay or discard that cap.
    """
    if not hasattr(pycolmap, "FeatureExtractionOptions"):
        raise RuntimeError("This bounded runner requires the PyCOLMAP 4.2 API; use a separately timed runner for 3.12")
    mode = validate_colmap_matching_mode(args)
    use_gpu = args.colmap_device == "cuda"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 4
    extraction.use_gpu = use_gpu
    extraction.gpu_index = "0"
    extraction.max_image_size = max(3200, width, height)
    extraction.sift.max_num_features = args.colmap_max_features
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 4
    matching.use_gpu = use_gpu
    matching.gpu_index = "0"
    if mode == "exhaustive":
        pairing = pycolmap.ExhaustivePairingOptions()
        pairing.block_size = 50  # Validated PyCOLMAP 4.2.1 default, explicitly frozen.
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = args.overlap
        pairing.quadratic_overlap = args.quadratic_overlap
        pairing.loop_detection = False
    if hasattr(pairing, "num_threads"):
        pairing.num_threads = 4
    device = pycolmap.Device.cuda if use_gpu else pycolmap.Device.cpu
    return extraction, matching, pairing, device


def colmap_pairing_policy(args, pairing, num_images):
    mode = validate_colmap_matching_mode(args)
    exhaustive = mode == "exhaustive"
    return {"matching_mode": mode,
            "pairing_options_type": "ExhaustivePairingOptions" if exhaustive else "SequentialPairingOptions",
            "pairing_pattern": "all_training_image_pairs" if exhaustive else (
                "powers_of_two_offsets" if args.quadratic_overlap else "consecutive_offsets"),
            "sequential_overlap": None if exhaustive else args.overlap,
            "quadratic_overlap": None if exhaustive else args.quadratic_overlap,
            "loop_detection": False,
            "exhaustive_block_size": pairing.block_size if exhaustive else None,
            "exhaustive_candidate_pair_count": num_images * (num_images - 1) // 2 if exhaustive else None,
            "reference_poses_used_for_pairing": False}


def spatial_samples(mask, count, rng):
    """One random valid pixel per occupied tile, then fill unused budget."""
    yy, xx = np.nonzero(mask)
    if len(yy) <= count:
        return yy, xx
    h, w = mask.shape
    gy = max(1, int(np.sqrt(count * h / w)))
    gx = max(1, count // gy)
    cell = np.minimum(yy * gy // h, gy - 1) * gx + np.minimum(xx * gx // w, gx - 1)
    order = rng.permutation(len(yy))
    _, first = np.unique(cell[order], return_index=True)
    selected = order[first]
    if len(selected) < count:
        remaining = np.ones(len(yy), dtype=bool)
        remaining[selected] = False
        fill = rng.choice(np.flatnonzero(remaining), count - len(selected), replace=False)
        selected = np.r_[selected, fill]
    return yy[selected], xx[selected]


def validate_vggt_repair(args, scene_name=None):
    """Keep no-BA inference ablations explicit and away from baseline outputs."""
    reference = getattr(args, "vggt_reference", "first")
    deduplicate = getattr(args, "vggt_deduplicate_exact_rgb", False)
    if reference not in {"first", "middle"}:
        raise ValueError("Unknown VGGT reference policy")
    changed = reference != "first" or deduplicate
    if changed:
        if args.method != "vggt":
            raise ValueError("VGGT inference ablations apply only to method vggt")
        if args.output is None:
            raise ValueError("VGGT inference ablations require an explicit separate --output")
        if args.resume:
            raise ValueError("VGGT inference ablations require a fresh output; --resume is unsupported")
        if scene_name is not None:
            default_output = Path(args.root) / "initialization" / scene_name / "vggt"
            if Path(args.output).resolve() == default_output.resolve():
                raise ValueError("VGGT inference ablations require a separate output from the baseline")
    return changed

def vggt_input_plan(frames, reference="first", deduplicate=False):
    """Choose model inputs using training RGB only, retaining every output image.

    Hashes are only candidate keys: any shared hash is checked by exact decoded
    RGB comparison. The middle reference is selected from the full frame list
    before deduplication. Its own frame is the representative of its group.
    """
    from PIL import Image
    if reference not in {"first", "middle"} or not frames:
        raise ValueError("A nonempty training list and valid reference policy are required")
    if any(f.get("split", "train") != "train" for f in frames):
        raise ValueError("VGGT inference inputs must contain training frames only")
    clean = [{key: f[key] for key in ("name", "image_path", "width", "height")} for f in frames]
    if len({f["name"] for f in clean}) != len(clean):
        raise ValueError("Duplicate VGGT input names")

    def pixels(index):
        frame = clean[index]
        with Image.open(frame["image_path"]) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        if rgb.shape != (frame["height"], frame["width"], 3):
            raise ValueError(f"Decoded RGB dimensions disagree: {frame['name']}")
        return rgb

    keys, representatives, group_for_original = [], [], []
    groups = {}
    for index in range(len(clean)):
        rgb = pixels(index)
        digest = hashlib.sha256(np.asarray(rgb.shape, dtype="<i8").tobytes() + rgb.tobytes()).hexdigest()
        keys.append(digest)
        if digest in groups:
            group = groups[digest]
            if not np.array_equal(rgb, pixels(representatives[group])):
                raise ValueError("RGB digest collision: exact decoded pixels disagree")
        else:
            group = len(representatives)
            groups[digest] = group
            representatives.append(index)
        group_for_original.append(group)
    reference_index = 0 if reference == "first" else len(clean) // 2
    if deduplicate:
        reference_group = group_for_original[reference_index]
        representatives[reference_group] = reference_index
        group_order = [reference_group] + [g for g in range(len(representatives)) if g != reference_group]
        inference_indices = [representatives[g] for g in group_order]
        inference_for_group = {g: i for i, g in enumerate(group_order)}
        original_to_inference = [inference_for_group[g] for g in group_for_original]
    else:
        inference_indices = [reference_index] + [i for i in range(len(clean)) if i != reference_index]
        reverse = {original: inference for inference, original in enumerate(inference_indices)}
        original_to_inference = [reverse[i] for i in range(len(clean))]
    inference_frames = [clean[i] for i in inference_indices]
    return inference_frames, original_to_inference, {
        "reference_policy": reference, "reference_original_index": reference_index,
        "reference_name": clean[reference_index]["name"],
        "deduplication": "exact_decoded_rgb" if deduplicate else "disabled",
        "num_original_training_frames": len(clean), "num_unique_rgb": len(representatives),
        "num_inference_images": len(inference_frames),
        "inference_input_names": [f["name"] for f in inference_frames],
        "inference_to_original_index": inference_indices,
        "original_to_inference_index": original_to_inference,
        "original_input_rgb_sha256": keys,
        "rgb_hash_definition": "sha256(little-endian int64 H,W,C plus contiguous RGB uint8 bytes)",
        "duplicate_hashes_verified_by_exact_pixels": True,
        "output_order": "unchanged original training frame order",
        "point_sampling": "unchanged per-original-frame budgets and RNG order",
        "reference_intrinsics_used": False, "reference_poses_used": False,
        "bundle_adjustment": False,
    }

def audit_network_export(depth, extrinsics, intrinsics, transform, original_to_inference,
                         cameras, official_unproject):
    """Check actual exported cameras against official same-prediction geometry.

    CPU-only; one dense official map at a time, up to nine deterministic valid
    pixels per inference image. No inference, optimization, or RNG use occurs.
    """
    if len(cameras) != len(original_to_inference):
        raise ValueError("Camera export lost original training images")
    if (not len(depth) or len(extrinsics) != len(depth) or len(intrinsics) != len(depth)
            or any(i < 0 or i >= len(depth) for i in original_to_inference)
            or set(original_to_inference) != set(range(len(depth)))):
        raise ValueError("Invalid inference-to-export camera mapping")
    report = {"status": "running", "same_predictions": True, "additional_model_runs": 0,
              "reference_data_used": False, "inference_images_checked": len(depth),
              "exported_cameras_checked": len(cameras), "sample_count": 0,
              "max_official_world_point_scaled_error": 0.,
              "max_native_projection_error_pixels": 0.,
              "max_network_projection_error_pixels": 0.,
              "max_exported_pose_error": 0.,
              # Network matrices are float32; inversion/reprojection can differ
              # by a few 1e-5 pixels even for correctly exported cameras.
              "world_scaled_tolerance": 2e-5, "pixel_tolerance": 1e-3,
              "pose_tolerance": 1e-9}
    inverse_transform = np.linalg.inv(transform)
    exports_by_inference = [[] for _ in depth]
    for original_index, inference_index in enumerate(original_to_inference):
        exports_by_inference[inference_index].append(original_index)
    for index, (d, ext, K) in enumerate(zip(depth, extrinsics, intrinsics)):
        d = np.asarray(d).reshape(d.shape[0], d.shape[1])
        valid = np.flatnonzero(np.isfinite(d) & (d > 0))
        if not len(valid):
            raise ValueError("No valid depth samples for camera export audit")
        selected = valid[np.unique(np.linspace(0, len(valid)-1, min(9, len(valid)), dtype=int))]
        ys, xs = np.unravel_index(selected, d.shape)
        c2w = w2c_to_c2w(ext)
        ours = unproject_selected(d, K, c2w, ys, xs)
        official = official_unproject(d[None, ..., None], ext[None], K[None])[0, ys, xs]
        if not np.isfinite(ours).all() or not np.isfinite(official).all():
            report.update(status="failed", error="Nonfinite unprojected audit samples", inference_index=index)
            return report
        scale = np.maximum(1., np.maximum(np.abs(official), np.abs(ours)))
        world_error = float(np.max(np.abs(ours-official)/scale))
        pixels = np.stack((xs, ys, np.ones_like(xs)), axis=-1)
        native_h = pixels @ inverse_transform.T
        native = native_h[:, :2] / native_h[:, 2:]
        local = ours @ ext[:3, :3].T + ext[:3, 3]
        projected = local @ np.asarray(K, dtype=np.float64).T
        network_error = float(np.max(np.abs(projected[:, :2]/projected[:, 2:] - pixels[:, :2])))
        for original_index in exports_by_inference[index]:
            camera = cameras[original_index]
            exported_pose = np.asarray(camera["c2w"], dtype=np.float64)
            if not np.isfinite(exported_pose).all() or not np.isfinite(camera["K"]).all():
                report.update(status="failed", error="Nonfinite exported camera", original_index=original_index)
                return report
            pose_error = float(np.max(np.abs(exported_pose-c2w)))
            exported_ext = np.linalg.inv(exported_pose)
            exported_local = ours @ exported_ext[:3, :3].T + exported_ext[:3, 3]
            projected = exported_local @ np.asarray(camera["K"], dtype=np.float64).T
            if not np.isfinite(projected).all() or np.any(np.abs(projected[:, 2]) < 1e-12):
                report.update(status="failed", error="Invalid exported projection", original_index=original_index)
                return report
            native_error = float(np.max(np.abs(projected[:, :2]/projected[:, 2:] - native)))
            report["max_exported_pose_error"] = max(report["max_exported_pose_error"], pose_error)
            report["max_native_projection_error_pixels"] = max(
                report["max_native_projection_error_pixels"], native_error)
        report["sample_count"] += len(selected)
        report["max_official_world_point_scaled_error"] = max(
            report["max_official_world_point_scaled_error"], world_error)
        report["max_network_projection_error_pixels"] = max(
            report["max_network_projection_error_pixels"], network_error)
    errors = [report[k] for k in ("max_official_world_point_scaled_error",
                                  "max_native_projection_error_pixels",
                                  "max_network_projection_error_pixels", "max_exported_pose_error")]
    passed = (np.isfinite(errors).all() and errors[0] <= report["world_scaled_tolerance"]
              and max(errors[1:3]) <= report["pixel_tolerance"] and errors[3] <= report["pose_tolerance"])
    report["status"] = "passed" if passed else "failed"
    return report


def network_initialize(args, frames, output, report):
    validate_vggt_repair(args)
    inference_frames = frames
    original_to_inference = list(range(len(frames)))
    if args.method == "vggt":
        plan_start = time.perf_counter()
        inference_frames, original_to_inference, plan = vggt_input_plan(
            frames, getattr(args, "vggt_reference", "first"),
            getattr(args, "vggt_deduplicate_exact_rgb", False))
        report["vggt_inference"] = plan
        report["timing_seconds"]["inference_input_plan"] = time.perf_counter() - plan_start
        save_json(output / "status.json", report)
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    repository = project_path(args.root, args.root / "external" / ("vggt" if args.method == "vggt" else "vggt-omega"))
    sys.path.insert(0, str(repository))
    checkpoint, checkpoint_hash = checkpoint_path(args.root, args.method)
    report["source"] = {"commit": git_commit(repository), "checkpoint": str(checkpoint),
                        "checkpoint_verified_sha256": checkpoint_hash,
                        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    begin = time.perf_counter()
    progress("load_model", method=args.method, checkpoint=str(checkpoint))
    if args.method == "vggt":
        from safetensors.torch import load_file
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        model = VGGT(enable_point=False, enable_track=False)
        state = load_file(str(checkpoint), device="cpu")
        state = {k: v for k, v in state.items()
                 if not k.startswith(("point_head.", "track_head."))}
        model.load_state_dict(state, strict=True)
        loader_kwargs = {"mode": "crop"}
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        model = VGGTOmega()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        model.load_state_dict(state, strict=True)
        loader_kwargs = {"mode": "balanced", "image_resolution": 416}
    del state
    model = model.eval().to("cuda")
    torch.cuda.synchronize()
    report["timing_seconds"]["load_model"] = time.perf_counter() - begin
    begin = time.perf_counter()
    progress("preprocess_images", num_images=len(inference_frames))
    images = load_and_preprocess_images([f["image_path"] for f in inference_frames], **loader_kwargs)
    net_h, net_w = images.shape[-2:]
    A = preprocess_transform(args.method, frames[0]["width"], frames[0]["height"], net_w, net_h)
    report["preprocessing"] = {"loader_options": loader_kwargs, "network_width": net_w,
                               "network_height": net_h, "original_to_network": A.tolist()}
    images_cpu = images
    images = images.to("cuda")
    torch.cuda.synchronize()
    report["timing_seconds"]["image_load_preprocess"] = time.perf_counter() - begin
    begin = time.perf_counter()
    progress("forward", method=args.method, num_images=len(inference_frames), width=net_w, height=net_h)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
        predictions = model(images)
    if args.method == "vggt":
        ext, K = pose_encoding_to_extri_intri(predictions["pose_enc"], (net_h, net_w))
    else:
        ext, K = encoding_to_camera(predictions["pose_enc"], (net_h, net_w))
    torch.cuda.synchronize()
    report["timing_seconds"]["forward_and_camera_decode"] = time.perf_counter() - begin
    begin = time.perf_counter()
    ext = ext.squeeze(0).float().cpu().numpy()
    K = K.squeeze(0).float().cpu().numpy()
    depth = predictions["depth"].squeeze(0).float().cpu().numpy()
    confidence = predictions["depth_conf"].squeeze(0).float().cpu().numpy()
    report["peak_torch_memory_bytes"] = {"allocated": torch.cuda.max_memory_allocated(),
                                          "reserved": torch.cuda.max_memory_reserved()}
    report["timing_seconds"]["copy_predictions_to_cpu"] = time.perf_counter() - begin
    del predictions, model, images
    torch.cuda.empty_cache()
    # No full-resolution upsampling or full dense 3D point buffer is needed.
    begin = time.perf_counter()
    cameras, xyz_list, rgb_list, valid_counts, thresholds = [], [], [], [], []
    rng = np.random.default_rng(args.seed)
    count_per_frame = args.max_points // len(frames)
    extra = args.max_points % len(frames)
    for i, frame in enumerate(frames):
        inference_index = original_to_inference[i]
        c2w = w2c_to_c2w(ext[inference_index])
        restored_K = np.linalg.inv(A) @ K[inference_index]
        if not np.isfinite(c2w).all() or not np.isfinite(restored_K).all():
            raise ValueError(f"Nonfinite predicted camera: {frame['name']}")
        cameras.append({"name": frame["name"], "width": frame["width"], "height": frame["height"],
                        "K": restored_K.tolist(), "c2w": c2w.tolist()})
        d = depth[inference_index].reshape(net_h, net_w)
        conf = confidence[inference_index].reshape(net_h, net_w)
        valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
        if not valid.any():
            raise ValueError(f"No valid depth: {frame['name']}")
        threshold = float(np.quantile(conf[valid], args.confidence_drop))
        valid &= conf >= threshold
        thresholds.append(threshold)
        valid_counts.append(int(valid.sum()))
        ys, xs = spatial_samples(valid, count_per_frame + int(i < extra), rng)
        xyz_list.append(unproject_selected(d, K[inference_index], c2w, ys, xs))
        rgb = images_cpu[inference_index].permute(1, 2, 0).numpy()
        rgb_list.append(np.clip(np.rint(rgb[ys, xs] * 255), 0, 255).astype(np.uint8))
    xyz, rgb = np.concatenate(xyz_list), np.concatenate(rgb_list)
    report["filtering"] = {"drop_confidence_quantile": args.confidence_drop,
                           "per_frame_thresholds": thresholds, "valid_pixels_per_frame": valid_counts,
                           "sampling": "equal per-frame budgets with spatial tile coverage then random fill",
                           "maximum_points": args.max_points}
    report["timing_seconds"]["filter_unproject"] = time.perf_counter() - begin
    if args.method == "vggt":
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        begin = time.perf_counter()
        audit = audit_network_export(depth, ext, K, A, original_to_inference, cameras,
                                     unproject_depth_map_to_point_map)
        report["export_equivalence"] = audit
        report["timing_seconds"]["export_equivalence"] = time.perf_counter() - begin
        save_json(output / "status.json", report)
        if audit["status"] != "passed":
            raise RuntimeError("VGGT native camera/official unprojection equivalence audit failed")
    return cameras, xyz, rgb


def colmap_initialize(args, frames, output, report):
    import pycolmap
    report["source"] = {"pycolmap": pycolmap.__version__}
    pycolmap.set_random_seed(args.seed)
    image_dir = output / "images"
    database = output / "database.db"
    if database.exists() and not args.resume:
        raise FileExistsError("COLMAP database exists; inspect it and explicitly use --resume")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = args.colmap_camera_model
    w, h = frames[0]["width"], frames[0]["height"]
    reader.camera_params, intrinsic_policy = colmap_intrinsic_parameters(args, frames)
    report["colmap_intrinsics"] = intrinsic_policy
    extraction, matching, pairing, device = colmap_frontend_options(pycolmap, args, w, h)
    pairing_policy = colmap_pairing_policy(args, pairing, len(frames))
    report["colmap_frontend"] = {
        "device": args.colmap_device, "sift_max_num_features": extraction.sift.max_num_features,
        "feature_limit_note": "SIFT feature budget; multiple orientations can yield more descriptors",
        "max_image_size": extraction.max_image_size, "input_width": w, "input_height": h,
        **pairing_policy, "random_seed": args.seed,
    }
    save_json(output / "status.json", report)
    begin = time.perf_counter()
    progress("colmap_extract", num_images=len(frames), width=w, height=h,
             device=args.colmap_device, max_num_features=args.colmap_max_features)
    pycolmap.extract_features(database_path=str(database), image_path=str(image_dir),
                             image_names=[f["name"] for f in frames], camera_mode=pycolmap.CameraMode.SINGLE,
                             reader_options=reader, extraction_options=extraction, device=device)
    report["timing_seconds"]["extract_features"] = time.perf_counter() - begin
    verification = pycolmap.TwoViewGeometryOptions()
    if hasattr(verification.ransac, "random_seed"):
        verification.ransac.random_seed = args.seed
    begin = time.perf_counter()
    progress("colmap_match", **pairing_policy, device=args.colmap_device)
    matcher = (pycolmap.match_exhaustive if pairing_policy["matching_mode"] == "exhaustive"
               else pycolmap.match_sequential)
    matcher(database_path=str(database), matching_options=matching,
            pairing_options=pairing, verification_options=verification, device=device)
    extra_pairs = endpoint_pairs(frames, args.loop_endpoints)
    if args.extra_pairs:
        names = {f["name"] for f in frames}
        for line in project_path(args.root, args.extra_pairs).read_text().splitlines():
            if line.strip():
                a, b = line.split()
                if a not in names or b not in names or a == b:
                    raise ValueError("Extra pairs must reference two different training images")
                extra_pairs.append((a, b))
    if extra_pairs:
        extra_pairs = list(dict.fromkeys(extra_pairs))
        pair_path = project_path(args.root, output / "extra_pairs.txt")
        pair_path.write_text("".join(f"{a} {b}\n" for a, b in extra_pairs), encoding="utf-8")
        extra_pairing = pycolmap.ImportedPairingOptions()
        extra_pairing.match_list_path = str(pair_path)
        pycolmap.match_image_pairs(database_path=str(database), matching_options=matching,
                                  pairing_options=extra_pairing, verification_options=verification,
                                   device=device)
    report["timing_seconds"]["matching_and_verification"] = time.perf_counter() - begin
    mapping = pycolmap.IncrementalPipelineOptions()
    mapping.max_runtime_seconds = args.colmap_max_runtime_seconds
    report["runtime_limit"] = {"seconds": args.colmap_max_runtime_seconds,
                               "scope": "incremental_mapping_including_retries",
                               "excludes": ["feature_extraction", "matching_and_verification", "export"]}
    mapping.num_threads = 4
    configure_intrinsic_refinement(mapping, args.colmap_intrinsics)
    mapping.ba_use_gpu = False  # Ceres CPU BA, deterministic device choice and <=4 threads.
    mapping.random_seed = args.seed
    mapping.mapper.num_threads = 4
    mapping.mapper.random_seed = args.seed
    mapping.triangulation.random_seed = args.seed
    initial_pair_policy = configure_colmap_initial_pair(pycolmap, database, mapping, args, frames)
    report["colmap_initial_pair"] = initial_pair_policy
    save_json(output / "status.json", report)
    raw_path = output / "colmap_models"
    raw_path.mkdir(exist_ok=True)
    save_json(output / "colmap_options.json", {"reader": reader.todict(), "extraction": extraction.todict(),
              "matching": matching.todict(), "pairing": pairing.todict(), "mapping": mapping.todict(),
              "verification": verification.todict(), "intrinsic_policy": intrinsic_policy,
              "initial_pair_policy": initial_pair_policy, "pairing_policy": pairing_policy})
    begin = time.perf_counter()
    progress("colmap_incremental_mapping")
    models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(image_dir),
                                         output_path=str(raw_path), options=mapping)
    report["timing_seconds"]["incremental_mapping_ba"] = time.perf_counter() - begin
    if not models:
        raise RuntimeError("COLMAP failed to initialize a model")
    best_id, reconstruction = max(models.items(), key=lambda kv: kv[1].num_reg_images())
    report["colmap"] = {"selected_model": best_id,
                        "model_registered_images": {str(k): v.num_reg_images() for k, v in models.items()},
                        "camera_model": args.colmap_camera_model,
                        "intrinsics": (f"shared {args.colmap_camera_model}; generic initial focal=1.2*max(W,H); "
                                       + ("single focal refined under square-pixel prior; "
                                          if args.colmap_camera_model == "SIMPLE_PINHOLE"
                                          else "independent fx/fy refined (legacy v1 reproduction); ")
                                       + "principal point fixed; no reference poses/intrinsics"
                                       if args.colmap_intrinsics == "estimate" else
                                       f"shared {args.colmap_camera_model}; fixed processed-image calibration; "
                                       "auxiliary calibration-assisted comparison; no reference poses"),
                        "intrinsic_policy": intrinsic_policy,
                        "initial_pair_policy": initial_pair_policy,
                        **pairing_policy,
                        "device": args.colmap_device, "sift_max_num_features": args.colmap_max_features,
                        "forced_loop_closure": False,
                        "loop_endpoint_candidate_count": args.loop_endpoints,
                        "extra_candidate_pairs": len(extra_pairs),
                        "extra_pair_file": str(output / "extra_pairs.txt") if extra_pairs else None,
                        "extra_pairs": str(args.extra_pairs) if args.extra_pairs else None}
    known = {f["name"]: f for f in frames}
    cameras = []
    for image in reconstruction.images.values():
        if not image.has_pose:
            continue
        camera = reconstruction.cameras[image.camera_id]
        if image.name not in known:
            raise ValueError("COLMAP returned an image outside training split")
        if str(camera.model.name) != args.colmap_camera_model:
            raise ValueError(f"Unexpected camera model {camera.model}")
        # COLMAP half-integer pixel centers -> OpenCV integer pixel centers.
        K = np.asarray(camera.calibration_matrix(), dtype=np.float64).copy()
        K[0, 2] -= .5
        K[1, 2] -= .5
        if args.colmap_intrinsics == "known-fixed" and not np.allclose(
                K, np.asarray(frames[0]["calibrated_K"]), rtol=0, atol=1e-8):
            raise RuntimeError("COLMAP changed the fixed calibrated intrinsics")
        cameras.append({"name": image.name, "width": camera.width, "height": camera.height,
                        "K": K.tolist(), "c2w": w2c_to_c2w(image.cam_from_world().matrix()).tolist()})
    frame_order = {f["name"]: i for i, f in enumerate(frames)}
    cameras.sort(key=lambda c: frame_order[c["name"]])
    points = list(reconstruction.points3D.values())
    if not points:
        raise RuntimeError("COLMAP returned no points")
    xyz = np.asarray([p.xyz for p in points])
    rgb = np.asarray([p.color for p in points], dtype=np.uint8)
    report["colmap"]["raw_num_points"] = len(points)
    report["colmap"]["mean_reprojection_error"] = reconstruction.compute_mean_reprojection_error()
    if len(xyz) > args.max_points:
        selected = np.random.default_rng(args.seed).choice(len(xyz), args.max_points, replace=False)
        xyz, rgb = xyz[selected], rgb[selected]
    return cameras, xyz, rgb


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("P4_ROOT", ".")))
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--method", choices=["colmap", "vggt", "omega"], required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--confidence-drop", type=float, default=.2)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--quadratic-overlap", action="store_true",
                        help="Use power-of-two temporal offsets instead of consecutive neighbors; default disabled")
    parser.add_argument("--colmap-device", choices=["cpu", "cuda"], default="cuda",
                        help="SIFT extraction and matching device; CPU mode requires CUDA_VISIBLE_DEVICES=")
    parser.add_argument("--colmap-matching", choices=["sequential", "exhaustive"], default="sequential",
                        help="Training pairs: temporal sequential or all-pairs exhaustive")
    parser.add_argument("--colmap-max-features", type=int, default=8192,
                        help="SIFT feature budget; 8192 preserves PyCOLMAP 4.2.1's existing default")
    parser.add_argument("--colmap-camera-model", choices=["SIMPLE_PINHOLE", "PINHOLE"],
                        default="SIMPLE_PINHOLE",
                        help="Shared single focal by default; PINHOLE reproduces the unconstrained v1 experiment")
    parser.add_argument("--colmap-intrinsics", choices=["estimate", "known-fixed"], default="estimate",
                        help="estimate preserves the RGB baseline; known-fixed is a separately labelled calibration-assisted control")
    parser.add_argument("--colmap-init-images", nargs=2, metavar=("NAME1", "NAME2"),
                        help="Optional two training image names for a controlled initial-pair experiment; default automatic")
    parser.add_argument("--colmap-max-runtime-seconds", type=int, default=1800,
                        help="Positive mapper runtime cap including retries; excludes feature extraction/matching/export")
    parser.add_argument("--extra-pairs", type=Path)
    parser.add_argument("--loop-endpoints", type=int, default=0,
                        help="Match first N x last N training views as verified loop candidates; default disabled")
    parser.add_argument("--max-frames", type=int, default=0, help="Smoke only; output is labelled smoke")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    validate_colmap_intrinsics_mode(args)
    validate_colmap_matching_mode(args)
    visible = validate_compute_environment(args)
    if not 0 <= args.confidence_drop < 1 or args.max_points < 1 or args.max_frames < 0:
        raise ValueError("Invalid filter, point count, or frame limit")
    if args.colmap_max_runtime_seconds <= 0:
        raise ValueError("COLMAP mapper runtime cap must be positive")
    if args.colmap_max_features < 1 or args.overlap < 1:
        raise ValueError("COLMAP feature budget and overlap must be positive")
    args.root = args.root.resolve()
    if (args.root / "configs/resource-migration.pending").exists():
        raise RuntimeError("Wait for resource migration to finish")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    args.scene = project_path(args.root, args.scene)
    scene = json.loads(args.scene.read_text())
    # Keep direct CLI calls as strict as the config-driven workflow. Decoding
    # held-out pixels here is integrity checking only, never a model input.
    from p1_train_support import validate_split_content
    validate_split_content(scene["frames"], project_root=args.root,
                           split_protocol=scene.get("split_protocol"))
    frames = train_frames(scene, args.root, args.max_frames)
    validate_colmap_initial_pair(args, frames)  # Reject held-out/wrong names before any device work.
    if args.colmap_intrinsics == "known-fixed":
        frames = calibrated_train_frames(scene, frames)
        colmap_intrinsic_parameters(args, frames)  # Reject model/calibration mismatch before launching work.
    if args.loop_endpoints and args.method != "colmap":
        raise ValueError("Loop candidate matching applies only to COLMAP")
    endpoint_pairs(frames, args.loop_endpoints)  # Validate before launching any computation.
    if args.max_points < len(frames):
        raise ValueError("Point budget must be at least number of frames")
    output = (args.output or args.root / "initialization" / scene["scene"] / args.method).resolve()
    if args.root not in output.parents:
        raise ValueError("Outputs must remain inside the new project root")
    if args.max_frames and not args.output:
        raise ValueError("Smoke runs require an explicit separate --output")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "cameras.json").exists():
        raise FileExistsError("Completed camera output already exists; never overwrite an experiment")
    random.seed(args.seed)
    np.random.seed(args.seed)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"
    report = {"schema_version": 1, "status": "running", "scene": scene["scene"], "method": args.method,
              "pid": os.getpid(), "cuda_visible_devices": visible, "seed": args.seed,
              "smoke": bool(args.max_frames), "input_manifest": str(args.scene),
              "input_manifest_sha256": hashlib.sha256(args.scene.read_bytes()).hexdigest(),
              "input_names": [f["name"] for f in frames], "num_input_images": len(frames),
              "timing_seconds": {}, "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    save_json(output / "status.json", report)
    begin = time.perf_counter()
    try:
        make_train_images(frames, output, args.root)
        implementation = colmap_initialize if args.method == "colmap" else network_initialize
        cameras, xyz, rgb = implementation(args, frames, output, report)
        cameras, xyz, normalization = normalize_scene_gauge(cameras, xyz, target_extent=10.0)
        report["scene_normalization"] = normalization
        missing = sorted({f["name"] for f in frames} - {c["name"] for c in cameras})
        report.update(num_registered_images=len(cameras), registration_rate=len(cameras) / len(frames),
                      missing_images=missing, num_initial_points=len(xyz))
        start_export = time.perf_counter()
        write_ply(output / "points.ply", xyz, rgb)
        write_colmap_text(output / "sparse/0", cameras, xyz, rgb)
        save_json(output / "cameras.json", {"schema_version": 1, "scene": scene["scene"],
                  "method": args.method, "coordinate_convention": "OpenCV c2w; x right y down z forward",
                  "cameras": cameras, "missing_images": missing, "scene_normalization": normalization})
        report["timing_seconds"]["export"] = time.perf_counter() - start_export
        report["timing_seconds"]["total"] = time.perf_counter() - begin
        report["status"] = "complete" if not missing else "partial_registration"
        save_json(output / "status.json", report)
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        report["timing_seconds"]["total"] = time.perf_counter() - begin
        save_json(output / "status.json", report)
        raise


if __name__ == "__main__":
    main()
