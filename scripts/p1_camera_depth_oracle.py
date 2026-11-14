#!/usr/bin/env python3
"""CPU reference-K diagnostic using the same exported VGGT depth samples.

Recover each original point's source-camera z and source image pixel, then
unproject with predicted or reference training K while retaining predicted poses.
The predicted-K control reuses the original baseline after a numerical check;
only the reference-K condition starts fresh 3DGS training. No new inference,
BA, tracking, held-out fitting, or fixed evaluation mapping is performed.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from p1_colmap_io import normalize_scene_gauge, write_colmap_text, write_ply
from p1_train_support import file_hash, fit_similarity, project_path, write_json

VARIANTS = ("pred-k-pred-pose", "ref-k-pred-pose")
SOURCE_PIXEL_ATOL = .02
PP_ATOL = PP_RTOL = 1e-5


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_ply(path):
    raw = Path(path).read_bytes()
    header, body = raw.split(b"end_header\n", 1)
    lines = header.decode("ascii").splitlines()
    expected = [f"property float {n}" for n in ("x", "y", "z", "nx", "ny", "nz")]
    expected += [f"property uchar {n}" for n in ("red", "green", "blue")]
    if lines[:2] != ["ply", "format binary_little_endian 1.0"] or lines[3:] != expected:
        raise ValueError("Unexpected original PLY layout")
    count = int(lines[2].removeprefix("element vertex "))
    dtype = [(n, "<f4") for n in ("x", "y", "z", "nx", "ny", "nz")]
    dtype += [(n, "u1") for n in ("red", "green", "blue")]
    if count <= 0 or len(body) != count * np.dtype(dtype).itemsize:
        raise ValueError("PLY count/payload mismatch")
    a = np.frombuffer(body, dtype=dtype)
    xyz = np.column_stack([a[n] for n in ("x", "y", "z")])
    rgb = np.column_stack([a[n] for n in ("red", "green", "blue")])
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite original points")
    return xyz, rgb


def validate_camera(camera):
    K, C = np.asarray(camera["K"], dtype=float), np.asarray(camera["c2w"], dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid positive pinhole K")
    if not np.allclose(K[2], [0, 0, 1], rtol=0, atol=1e-10) or max(abs(K[0, 1]), abs(K[1, 0])) > 1e-10:
        raise ValueError("Only unskewed pinhole K is supported")
    if C.shape != (4, 4) or not np.isfinite(C).all() or not np.allclose(C[3], [0, 0, 0, 1], rtol=0, atol=1e-10):
        raise ValueError("Invalid homogeneous c2w")
    if not np.allclose(C[:3, :3].T @ C[:3, :3], np.eye(3), rtol=0, atol=2e-5) or abs(np.linalg.det(C[:3, :3]) - 1) > 2e-5:
        raise ValueError("Invalid camera rotation")


def frame_counts(status, point_count, frame_count):
    filtering = status["filtering"]
    per, extra = divmod(int(filtering["maximum_points"]), frame_count)
    valid = filtering["valid_pixels_per_frame"]
    if len(valid) != frame_count:
        raise ValueError("Source frame count metadata mismatch")
    counts = np.array([min(int(v), per + int(i < extra)) for i, v in enumerate(valid)], dtype=np.int64)
    if np.any(counts <= 0) or counts.sum() != point_count:
        raise ValueError("Source frame blocks do not cover original point identities")
    return counts


def recover_depth_samples(xyz, cameras, counts, preprocessing):
    """Use known frame blocks; stored camera-z has original normalized world units."""
    A = np.asarray(preprocessing["original_to_network"], dtype=float)
    if A.shape != (3, 3) or not np.isfinite(A).all():
        raise ValueError("Invalid saved native-to-network transform")
    width, height = preprocessing["network_width"], preprocessing["network_height"]
    inverse_A = np.linalg.inv(A)
    native, grids, depths, frames = [], [], [], []
    start, max_grid_error = 0, 0.0
    for i, (camera, count) in enumerate(zip(cameras, counts)):
        validate_camera(camera)
        E = np.linalg.inv(np.asarray(camera["c2w"], dtype=float))
        local = np.asarray(xyz[start:start + count], dtype=float) @ E[:3, :3].T + E[:3, 3]
        if len(local) != count or not np.isfinite(local).all() or np.any(local[:, 2] <= 0):
            raise ValueError("Original source-camera depth must be finite and positive")
        pixels = local @ np.asarray(camera["K"], dtype=float).T
        pixels /= pixels[:, 2:]
        network = pixels @ A.T
        network = network[:, :2] / network[:, 2:]
        grid = np.rint(network).astype(np.int64)
        error = float(np.max(np.abs(network - grid)))
        max_grid_error = max(max_grid_error, error)
        if error > SOURCE_PIXEL_ATOL:
            raise ValueError(f"Original source pixel recovery failed for {camera['name']}: {error}")
        if np.any(grid < 0) or np.any(grid[:, 0] >= width) or np.any(grid[:, 1] >= height):
            raise ValueError("Original source grid lies outside the saved network image")
        xy = np.column_stack([grid, np.ones(count)]) @ inverse_A.T
        native.append(xy[:, :2] / xy[:, 2:])
        grids.append(grid)
        depths.append(local[:, 2])
        frames.append(np.full(count, i, dtype=np.int64))
        start += count
    if start != len(xyz) or len(counts) != len(cameras):
        raise ValueError("Source sample coverage mismatch")
    return {"point_ids": np.arange(1, len(xyz) + 1, dtype=np.int64),
        "source_frame_indices": np.concatenate(frames), "counts": np.asarray(counts),
        "frame_names": np.asarray([c["name"] for c in cameras]),
        "xy_native": np.concatenate(native), "xy_network": np.concatenate(grids),
        "depth_camera_z": np.concatenate(depths)}, {
        "source_grid_max_error_pixels": max_grid_error, "source_grid_tolerance_pixels": SOURCE_PIXEL_ATOL,
        "num_samples": int(start), "depth_units": "Original normalized VGGT world units; camera-z, not ray length",
        "source": "Recovered from known source-frame blocks of the frozen float32 PLY from the original VGGT forward pass",
        "precision_note": "Depth samples inherit PLY float32 export rounding; this is not a saved full-resolution raw depth tensor",
        "new_network_forward_passes": 0, "reference_conditioned_depth_prediction": False}


def unproject_samples(samples, cameras):
    out = np.empty((len(samples["point_ids"]), 3), dtype=np.float64)
    start = 0
    for camera, count in zip(cameras, samples["counts"]):
        pixels = np.column_stack([samples["xy_native"][start:start + count], np.ones(count)])
        local = (pixels @ np.linalg.inv(np.asarray(camera["K"], dtype=float)).T) * samples["depth_camera_z"][start:start + count, None]
        C = np.asarray(camera["c2w"], dtype=float)
        out[start:start + count] = local @ C[:3, :3].T + C[:3, 3]
        start += count
    if start != len(out) or not np.isfinite(out).all():
        raise ValueError("Invalid re-unprojected point cloud")
    return out


def branch_geometry(samples, original_cameras, training_frames, alignment, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown published reference-K diagnostic condition")
    ref_K, ref_pose = variant.startswith("ref-k"), False
    cameras = copy.deepcopy(original_cameras)
    for camera, frame in zip(cameras, training_frames):
        if ref_K:
            camera["K"] = copy.deepcopy(frame.get("K_ref", frame.get("K")))
        validate_camera(camera)
    xyz = unproject_samples(samples, cameras)
    cameras, xyz, normalization = normalize_scene_gauge(cameras, xyz, target_extent=10)
    # The shared helper is named for RGB-only initialization; override its
    # provenance when branch cameras explicitly use training references.
    normalization.update(policy="branch_training_camera_centroid_and_1.1_max_radius",
                         uses_reference_poses=ref_pose)
    return cameras, xyz, normalization


def source_projection_error(xyz, cameras, samples):
    start, maximum, minimum_depth = 0, 0.0, float("inf")
    for camera, count in zip(cameras, samples["counts"]):
        E = np.linalg.inv(np.asarray(camera["c2w"]))
        local = np.asarray(xyz[start:start + count], dtype=float) @ E[:3, :3].T + E[:3, 3]
        projected = local @ np.asarray(camera["K"]).T
        uv = projected[:, :2] / projected[:, 2:]
        maximum = max(maximum, float(np.max(np.abs(uv - samples["xy_native"][start:start + count]))))
        minimum_depth = min(minimum_depth, float(local[:, 2].min()))
        start += count
    if not np.isfinite(maximum) or minimum_depth <= 0 or maximum > .001:
        raise ValueError("Exported points do not project consistently through their branch source cameras")
    return {"max_source_projection_error_pixels": maximum, "minimum_source_camera_z": minimum_depth}


def load_context(root, config_path):
    root = Path(root).absolute().resolve(strict=True)
    def path(value, exists=True):
        value = Path(value)
        return project_path(value if value.is_absolute() else root / value, must_exist=exists, root=root)
    config_path = path(config_path)
    cfg = read_json(config_path)
    if tuple(cfg.get("variants", ())) != VARIANTS:
        raise ValueError("Expected the published baseline and ref-K/pred-pose variants in order")
    for name, wanted in cfg.get("input_sha256", {}).items():
        if file_hash(path(name)) != wanted:
            raise ValueError("Frozen input changed: " + name)
    manifest_path, initial, model = path(cfg["manifest"]), path(cfg["baseline"]["initialization"]), path(cfg["baseline"]["model"])
    output = path(cfg["initialization_root"], False)
    for protected in (initial, model, manifest_path.parent):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("New outputs must be separate from original inputs")
    source_paths = [manifest_path, config_path] + [path(initial / f) for f in ("cameras.json", "points.ply", "status.json")]
    source_paths += [path(model / f) for f in ("alignment.json", "training_protocol.json", "training_status.json", "training_curve.jsonl")]
    hashes = {p.relative_to(root).as_posix(): file_hash(p) for p in source_paths}
    manifest, document, status = read_json(manifest_path), read_json(initial / "cameras.json"), read_json(initial / "status.json")
    train = [f for f in manifest["frames"] if f["split"] == "train"]
    cameras, names = document["cameras"], [f["name"] for f in train]
    if manifest.get("scene") != "re10k-1" or document.get("method") != "vggt" or len(names) != 185 or len(set(names)) != 185:
        raise ValueError("This protocol requires the original 185-image Re10k VGGT baseline")
    if [c["name"] for c in cameras] != names or status.get("input_names") != names or status.get("status") != "complete":
        raise ValueError("Original camera coverage/order/status mismatch")
    if status.get("input_manifest_sha256") != file_hash(manifest_path):
        raise ValueError("Original initialization manifest hash mismatch")
    for c, f in zip(cameras, train):
        if (c["width"], c["height"]) != (f["width"], f["height"]):
            raise ValueError("Original camera/image dimensions mismatch")
        validate_camera(c)
        validate_camera({"K": f.get("K_ref", f.get("K")), "c2w": f.get("c2w_ref", f.get("c2w"))})
    xyz, rgb = read_ply(initial / "points.ply")
    filtering = status["filtering"]
    if len(xyz) != 100000 or status.get("num_initial_points") != 100000 or filtering.get("drop_confidence_quantile") != .2 or filtering.get("maximum_points") != 100000:
        raise ValueError("Expected the original 100000 sampled VGGT points")
    if status["preprocessing"]["loader_options"] != {"mode": "crop"}:
        raise ValueError("Expected the original VGGT crop preprocessing")
    alignment = read_json(model / "alignment.json")
    if alignment.get("fit_names") != names or alignment.get("fit_camera_count") != 185:
        raise ValueError("Baseline alignment verification must use all and only training reference poses")
    fitted = fit_similarity([c["c2w"] for c in cameras], [f.get("c2w_ref", f.get("c2w")) for f in train])
    if any(not np.allclose(alignment[k], fitted[k], rtol=1e-9, atol=1e-9) for k in ("scale", "rotation", "translation")):
        raise ValueError("Saved training alignment does not reproduce from original cameras")
    training, trained = read_json(model / "training_protocol.json"), read_json(model / "training_status.json")
    for key, file in (("manifest_sha256", manifest_path), ("cameras_sha256", initial / "cameras.json"), ("points_sha256", initial / "points.ply")):
        if training.get(key) != file_hash(file):
            raise ValueError("Reusable baseline training input changed: " + key)
    if trained.get("status") != "complete" or trained.get("iteration") != 30000 or training.get("seed") != 42 or training.get("checkpoint") is not None:
        raise ValueError("Baseline must be an uninterrupted complete seed42 30k run")
    if training.get("resolved_training_configuration") != cfg["training"]:
        raise ValueError("New training recipe must match the original control")
    rows = [json.loads(v) for v in (model / "training_curve.jsonl").read_text().splitlines() if v.strip()]
    if [r["iteration"] for r in rows] != list(range(100, 30001, 100)) or any(not np.isfinite(r[k]) for r in rows for k in ("loss", "l1", "gaussian_count")) or any(r["gaussian_count"] <= 0 for r in rows):
        raise ValueError("Baseline curve does not establish complete finite training")
    samples, recovery = recover_depth_samples(xyz, cameras, frame_counts(status, len(xyz), len(cameras)), status["preprocessing"])
    pp_cams, pp_xyz, _ = branch_geometry(samples, cameras, train, alignment, VARIANTS[0])
    pp_checks = {"points": bool(np.allclose(pp_xyz, xyz, rtol=PP_RTOL, atol=PP_ATOL)),
        "K": bool(np.allclose([c["K"] for c in pp_cams], [c["K"] for c in cameras], rtol=PP_RTOL, atol=PP_ATOL)),
        "c2w": bool(np.allclose([c["c2w"] for c in pp_cams], [c["c2w"] for c in cameras], rtol=PP_RTOL, atol=PP_ATOL))}
    if not all(pp_checks.values()):
        raise ValueError("Recovered predicted/predicted initialization does not reproduce the original baseline")
    pp_evidence = {"passed": True, "checks": pp_checks, "atol": PP_ATOL, "rtol": PP_RTOL,
        "maximum_point_absolute_difference": float(np.max(np.abs(pp_xyz - xyz))),
        "baseline_training_reuse": "Original files are copied byte-for-byte after this gate; existing 30k result is not a new training run"}
    return dict(root=root, cfg=cfg, config_path=config_path, output=output, manifest_path=manifest_path,
        initial=initial, model=model, manifest=manifest, original=document, status=status, train=train,
        cameras=cameras, xyz=xyz, rgb=rgb, names=names, alignment=alignment, samples=samples,
        source_hashes=hashes, recovery=recovery, pp_equivalence=pp_evidence)


def sidecar(context, variant, directory):
    c = context
    return {"schema_version": 1, "kind": "camera-depth-oracle", "variant": variant,
        "baseline_initialization": c["initial"].relative_to(c["root"]).as_posix(),
        "baseline_model": c["model"].relative_to(c["root"]).as_posix(),
        "baseline_cameras_sha256": file_hash(c["initial"] / "cameras.json"),
        "baseline_points_sha256": file_hash(c["initial"] / "points.ply"),
        "manifest_sha256": file_hash(c["manifest_path"]),
        "config_path": c["config_path"].relative_to(c["root"]).as_posix(), "config_sha256": file_hash(c["config_path"]),
        "cameras_sha256": file_hash(directory / "cameras.json"), "points_sha256": file_hash(directory / "points.ply"),
        "reference_usage": {"training_K": variant.startswith("ref-k"), "training_pose": variant.endswith("ref-pose"), "heldout_fit_or_optimization": False},
        "cameras_extent_policy": "normal", "evaluation_alignment_policy": "normal_train_fit",
        "depth_source": "Original VGGT source-camera-z samples recovered from its exported point cloud; no new inference",
        "reference_conditioned_depth_prediction": False}


def audit_variant(context, variant):
    c, directory = context, context["output"] / variant
    for name in ("cameras.json", "points.ply", "training-context.json", "status.json"):
        project_path(directory / name, root=c["root"])
    expected_cams, expected_xyz, normalization = branch_geometry(c["samples"], c["cameras"], c["train"], c["alignment"], variant)
    document, status = read_json(directory / "cameras.json"), read_json(directory / "status.json")
    xyz, rgb = read_ply(directory / "points.ply")
    if not np.array_equal(rgb, c["rgb"]) or xyz.shape != c["xyz"].shape or [v["name"] for v in document["cameras"]] != c["names"]:
        raise ValueError("Branch lost original source point/color identities or training cameras")
    if variant == VARIANTS[0]:
        for name in ("cameras.json", "points.ply"):
            if file_hash(directory / name) != file_hash(c["initial"] / name):
                raise ValueError("Reusable PP control must retain original file bytes")
    elif not np.array_equal(xyz, expected_xyz.astype(np.float32)) or document["cameras"] != expected_cams or document["scene_normalization"] != normalization:
        raise ValueError("Branch differs from its declared depth/camera re-unprojection")
    if read_json(directory / "training-context.json") != sidecar(c, variant, directory):
        raise ValueError("Training context does not describe normal branch evaluation/normalization")
    hashes = {n: file_hash(directory / n) for n in ("cameras.json", "points.ply", "training-context.json")}
    if status.get("status") != "complete" or status.get("output_hashes") != hashes:
        raise ValueError("Branch status or output hashes disagree")
    projections = source_projection_error(xyz, document["cameras"], c["samples"])
    centers = np.asarray([v["c2w"] for v in document["cameras"]])[:, :3, 3]
    extent = float(1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())
    if not np.isclose(extent, 10., rtol=0, atol=1e-8):
        raise ValueError("Branch normalization did not produce camera extent 10")
    return {"variant": variant, "status": "passed", "num_initial_points": len(xyz),
        "num_registered_images": len(centers), "rgb_order_preserved": True, "camera_extent": extent,
        "points_equal_original": bool(np.array_equal(xyz, c["xyz"])), "output_hashes": hashes, **projections,
        "training": "reuse_verified_original_control" if variant == VARIANTS[0] else "requires_new_30000_step_training"}


def run(root, config_path, action="prepare"):
    if action not in ("prepare", "audit") or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use prepare/audit in a CPU environment with CUDA_VISIBLE_DEVICES=")
    started = time.perf_counter()
    c = load_context(root, config_path)
    output = c["output"]
    if action == "prepare":
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise FileNotFoundError(output)
    report = {"schema_version": 1, "status": "running", "kind": "camera-depth-oracle", "runs": [],
        "source_sha256": c["source_hashes"], "source_recovery": c["recovery"], "pp_equivalence": c["pp_equivalence"],
        "interpretation": "Reference-K-assisted re-unprojection and complete initialization pipeline effects; predicted poses retained; VGGT did not condition its depth prediction on reference K",
        "evaluation_alignment_policy": "Each arm fits its normal training-only global Sim3; reference poses never enter point backprojection"}
    try:
        gauge_record = {"purpose": "Original train-only evaluation alignment verification; not an input to the published K-only backprojection", "alignment": c["alignment"]}
        if action == "prepare":
            np.savez_compressed(output / "source-depth-samples.npz", **c["samples"])
            write_json(output / "depth-gauge-alignment.json", gauge_record)
        if read_json(project_path(output / "depth-gauge-alignment.json", root=c["root"])) != gauge_record:
            raise ValueError("Saved depth-gauge conversion audit changed")
        with np.load(project_path(output / "source-depth-samples.npz", root=c["root"]), allow_pickle=False) as stored:
            if set(stored.files) != set(c["samples"]) or any(not np.array_equal(stored[k], v) for k, v in c["samples"].items()):
                raise ValueError("Saved source depth/pixel sample provenance changed")
        for variant in VARIANTS:
            directory = output / variant
            if action == "prepare":
                directory.mkdir()
                cameras, xyz, normalization = branch_geometry(c["samples"], c["cameras"], c["train"], c["alignment"], variant)
                if variant == VARIANTS[0]:
                    for name in ("cameras.json", "points.ply"):
                        shutil.copyfile(c["initial"] / name, directory / name)
                    cameras, xyz = c["cameras"], c["xyz"]
                else:
                    write_ply(directory / "points.ply", xyz, c["rgb"])
                    write_json(directory / "cameras.json", {"schema_version": 1, "scene": "re10k-1", "method": "vggt-camera-depth-oracle", "variant": variant,
                        "coordinate_convention": "OpenCV c2w; x right y down z forward", "cameras": cameras,
                        "missing_images": [], "scene_normalization": normalization})
                write_colmap_text(directory / "sparse/0", cameras, xyz, c["rgb"])
                write_json(directory / "training-context.json", sidecar(c, variant, directory))
                write_json(directory / "status.json", {"schema_version": 1, "status": "complete", "scene": "re10k-1", "method": "vggt-camera-depth-oracle", "variant": variant,
                    "input_names": c["names"], "num_input_images": 185, "num_registered_images": 185,
                    "num_initial_points": 100000, "registration_rate": 1., "missing_images": [], "smoke": False,
                    "seed": 42, "input_manifest_sha256": file_hash(c["manifest_path"]), "bundle_adjustment": False,
                    "reference_camera_inputs": variant != VARIANTS[0], "training_context": "training-context.json",
                    "output_hashes": {n: file_hash(directory / n) for n in ("cameras.json", "points.ply", "training-context.json")}})
            report["runs"].append(audit_variant(c, variant))
        if any(file_hash(c["root"] / name) != value for name, value in c["source_hashes"].items()):
            raise ValueError("Original baseline/configuration inputs changed")
        report.update(status="passed", source_samples_sha256=file_hash(output / "source-depth-samples.npz"))
    except BaseException as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        if action == "prepare" and "directory" in locals() and (directory / "status.json").exists():
            status = read_json(directory / "status.json")
            status.update(status="failed", error=str(exc))
            write_json(directory / "status.json", status)
        raise
    finally:
        report["cpu_seconds"] = time.perf_counter() - started
        if action == "prepare":
            write_json(output / "oracle-audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path, default=Path("configs/part1-camera-depth-oracle-v1.json"))
    args = parser.parse_args()
    result = run(args.root, args.config, args.action)
    print(json.dumps({"status": result["status"], "runs": len(result["runs"]), "cpu_seconds": result["cpu_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
