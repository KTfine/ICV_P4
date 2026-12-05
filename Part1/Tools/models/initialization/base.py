#!/usr/bin/env python3
"""RGB-only COLMAP, VGGT and VGGT-Omega adapters for the frozen Part 1 comparison."""
import json
from Part1.Tools.configs.paths import PART1_RUNTIME
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from Part1.Tools.data.colmap_io import (
    normalize_scene_gauge,
    preprocess_transform,
    unproject_selected,
    w2c_to_c2w,
    write_colmap_text,
    write_ply,
)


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
    if not any(resolved.is_relative_to(base.resolve()) for base in (Path(root),PART1_RUNTIME)):
        raise ValueError(f"Resource must be inside the project or its runtime cache: {path}")
    return resolved


def checkpoint_path(root, method):
    from Part1.Tools.configs.assets import weight
    repo = "facebook/VGGT-1B" if method == "vggt" else "facebook/VGGT-Omega"
    filename = "model.safetensors" if method == "vggt" else "vggt_omega_1b_416_reproduce.pt"
    item = weight(repo,filename)
    path = project_path(root, root / item['path'])
    if not path.is_file():
        raise FileNotFoundError(f"Place the pretrained weight at {path}")
    if path.stat().st_size != item['size_bytes']:
        raise ValueError(f"Pretrained weight size mismatch: {path}")
    return path, item['sha256']


def train_frames(scene, root):
    # No reference K/c2w is copied into the inference interface.
    frames = [{"name": f["name"], "image_path": f["image_path"],
               "width": int(f.get("width", scene["width"])),
               "height": int(f.get("height", scene["height"]))}
              for f in scene["frames"] if f["split"] == "train"]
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


def colmap_intrinsic_parameters(args, frames):
    """Initialize shared SIMPLE_PINHOLE intrinsics from RGB dimensions only."""
    w, h = frames[0]["width"], frames[0]["height"]
    focal = 1.2 * max(w, h)
    return f"{focal},{w / 2},{h / 2}", {
        "mode": "estimate", "comparison_role": "main_rgb_baseline",
        "source": "generic 1.2*max(width,height) focal; image-center principal point",
        "reference_intrinsics_used": False, "reference_poses_used": False}


def configure_intrinsic_refinement(mapping):
    mapping.ba_refine_focal_length = True
    mapping.ba_refine_principal_point = False
    mapping.ba_refine_extra_params = False


def endpoint_pairs(frames, count):
    if count < 0 or 2 * count > len(frames):
        raise ValueError("Loop endpoint count must fit two nonoverlapping training subsets")
    if count == 0:
        return []
    return [(a["name"], b["name"]) for a in frames[:count] for b in frames[-count:]]


def colmap_frontend_options(pycolmap, args, width, height):
    """Build the frozen GPU SIFT and sequential pairing options for PyCOLMAP 4.2.1."""
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 4
    extraction.use_gpu = True
    extraction.gpu_index = "0"
    extraction.max_image_size = max(3200, width, height)
    extraction.sift.max_num_features = args.colmap_max_features
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 4
    matching.use_gpu = True
    matching.gpu_index = "0"
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = args.overlap
    pairing.quadratic_overlap = args.quadratic_overlap
    pairing.loop_detection = False
    if hasattr(pairing, "num_threads"):
        pairing.num_threads = 4
    return extraction, matching, pairing, pycolmap.Device.cuda


def colmap_pairing_policy(args, pairing, num_images):
    return {"matching_mode": "sequential", "pairing_options_type": "SequentialPairingOptions",
            "pairing_pattern": "powers_of_two_offsets", "sequential_overlap": args.overlap,
            "quadratic_overlap": args.quadratic_overlap, "loop_detection": False,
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
    inference_frames = frames
    original_to_inference = list(range(len(frames)))
    import torch
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    repository = project_path(args.root, PART1_RUNTIME / "external" / ("vggt" if args.method == "vggt" else "vggt-omega"))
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
    if database.exists():
        raise FileExistsError("COLMAP requires a fresh database for each run")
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
    pycolmap.match_sequential(database_path=str(database), matching_options=matching,
                             pairing_options=pairing, verification_options=verification, device=device)
    extra_pairs = endpoint_pairs(frames, args.loop_endpoints)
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
    configure_intrinsic_refinement(mapping)
    mapping.ba_use_gpu = False  # Ceres CPU BA, deterministic device choice and <=4 threads.
    mapping.random_seed = args.seed
    mapping.mapper.num_threads = 4
    mapping.mapper.random_seed = args.seed
    mapping.triangulation.random_seed = args.seed
    initial_pair_policy = {"selection": "automatic", "reference_poses_used": False}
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
                        "intrinsics": "shared SIMPLE_PINHOLE; generic focal=1.2*max(W,H); single focal refined; principal point fixed; RGB only",
                        "intrinsic_policy": intrinsic_policy,
                        "initial_pair_policy": initial_pair_policy,
                        **pairing_policy,
                        "device": args.colmap_device, "sift_max_num_features": args.colmap_max_features,
                        "forced_loop_closure": False,
                        "loop_endpoint_candidate_count": args.loop_endpoints,
                        "extra_candidate_pairs": len(extra_pairs),
                        "extra_pair_file": str(output / "extra_pairs.txt") if extra_pairs else None}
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
