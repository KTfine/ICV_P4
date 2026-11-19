"""Independent held-out rendering, trajectory metrics and paired comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import storage
from dataset import SCENES, prepare_rgb, reference_image, file_hash, validate_recorded_selection
from cameras import load_references, align_training_trajectory, camera_in_model_coordinates

EVALUATION_ID = "heldout-midpoint-sim3-rgb-v2"

def image_scores(predicted, reference, perceptual):
    import torch
    import torch.nn.functional as functional
    if predicted.shape != reference.shape or predicted.ndim != 3 or predicted.shape[0] != 3:
        raise ValueError("Render and reference must have identical RGB CHW shapes.")
    if not torch.isfinite(predicted).all() or not torch.isfinite(reference).all():
        raise ValueError("Nonfinite image values cannot be scored.")
    x, y = predicted.clamp(0, 1)[None], reference[None]
    error = (x - y).square().mean()
    if error == 0:
        raise ValueError("Infinite PSNR from an exactly equal render/reference cannot be stored as a finite measurement.")
    psnr = -10 * torch.log10(error)
    coordinates = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    gaussian = torch.exp(-coordinates.square() / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None].expand(3, 1, 11, 11)
    mean = lambda image: functional.conv2d(image, kernel, groups=3)
    mx, my = mean(x), mean(y)
    vx, vy, covariance = mean(x*x) - mx*mx, mean(y*y) - my*my, mean(x*y) - mx*my
    ssim = (((2*mx*my + 0.01**2) * (2*covariance + 0.03**2)) /
            ((mx*mx + my*my + 0.01**2) * (vx + vy + 0.03**2))).mean()
    lpips = perceptual(x * 2 - 1, y * 2 - 1).mean()
    return {"psnr": float(psnr), "ssim": float(ssim), "lpips": float(lpips)}


def evaluate_standard_scene(model, state, record, workspace):
    validate_recorded_selection(record, record["dataset"])
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    path = Path(record["reference_file"])
    if file_hash(path) != record["reference_sha256"]:
        raise ValueError("Reference camera metadata changed during the paired experiment.")
    metadata, references = load_references(path, record["dataset"], record["full_train_ids"] + record["eval_ids"], split=record)
    alignment = align_training_trajectory(state["poses_c2w"], references, record["input_ids"])
    perceptual = lpips.LPIPS(net="vgg", version="0.1").cuda().eval()
    totals = {key: 0.0 for key in ("psnr", "ssim", "lpips")}
    frame_scores = []
    preview_path = workspace / "preview.png"
    transform = metadata["reference_transform"]
    with torch.no_grad():
        for image_id in record["eval_ids"]:
            reference_image, normalized = prepare_rgb(record["dataset"], record["rgb_dir"], image_id, transform)
            camera = references[image_id]
            if reference_image.size != (camera["width"], camera["height"]):
                raise ValueError("Evaluation intrinsics/dimensions must describe the processed reference RGB.")
            reference = torch.from_numpy(np.asarray(reference_image).copy()).cuda().permute(2, 0, 1).float() / 255
            w2c = camera_in_model_coordinates(camera["c2w"], alignment)
            predicted = model.render(w2c, camera["K"], camera["width"], camera["height"])
            scores = image_scores(predicted, reference, perceptual)
            frame_scores.append({"image_id": image_id, **scores})
            for key in totals:
                totals[key] += scores[key]
            if image_id == record["preview_image_id"] or record.get("save_all_renders", False):
                pixels = predicted.clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
                if image_id == record["preview_image_id"]:
                    Image.fromarray(pixels).save(preview_path)
                if record.get("save_all_renders", False):
                    renders = workspace / "renders"
                    renders.mkdir(exist_ok=True)
                    Image.fromarray(pixels).save(renders / f"{image_id}.png")
    metrics = {key: value / len(record["eval_ids"]) for key, value in totals.items()}
    metrics.update({key: alignment[key] for key in ("ate_rmse", "rotation_error_deg")})
    metrics.update({key: state.get(key) for key in ("initialization_seconds", "total_seconds", "peak_vram_gb")})
    metrics["num_registered_views"] = len(alignment["registered_ids"])
    # Detailed audit and model checkpoints stay outside the public report tree.
    audit = {"evaluation_split": record["evaluation_split"], "evaluated_ids": record["eval_ids"],
             "reference_kind": metadata["reference_kind"], "units": metadata["units"],
             "source": metadata["source"], "registered_ids": alignment["registered_ids"],
             "poses_c2w": state["poses_c2w"], "per_frame_scores": frame_scores,
             "alignment": {key: np.asarray(alignment[key]).tolist() for key in ("scale", "rotation", "translation")}}
    if "reconstruction_diagnostics" in state:
        audit["reconstruction_diagnostics"] = state["reconstruction_diagnostics"]
    if "reevaluation" in record:
        audit["reevaluation"] = record["reevaluation"]
    if "reference_correction" in metadata:
        audit["reference_correction"] = metadata["reference_correction"]
    storage.write_json(workspace / "evaluation.json", audit)
    return {"metrics": metrics, "evaluation_split": record["evaluation_split"], "evaluated_ids": record["eval_ids"],
            "preview_path": str(preview_path), "reference_transform": normalized}


def evaluate_scene(model, state, record, workspace):
    """Keep primary scoring unchanged; audit alignment on original camera IDs."""
    result = evaluate_standard_scene(model, state, record, workspace)
    supplement = state["reconstruction_diagnostics"].get("keyframe_supplementation")
    if supplement is None:
        return result
    original_ids = supplement["native_registered_ids"]
    poses = state["poses_c2w"]
    if not set(original_ids) <= set(poses) or len(set(original_ids)) != len(original_ids):
        raise ValueError("Invalid common native-camera alignment support.")
    same_support = set(original_ids) == set(poses)
    common_result = result
    if not same_support:
        auxiliary = Path(workspace) / "native-support-evaluation"
        auxiliary.mkdir(exist_ok=False)
        filtered = {**state, "poses_c2w": {i: poses[i] for i in original_ids}}
        common_result = evaluate_standard_scene(model, filtered, record, auxiliary)
    storage.write_json(Path(workspace) / "native-support-result.json", {
        "native_registered_ids": original_ids, "primary_result_reused": same_support,
        "reference_sha256": record["reference_sha256"], "evaluation_split": record["evaluation_split"],
        "metrics": common_result["metrics"], "evaluated_ids": common_result["evaluated_ids"]})
    return result


def compare_round(model_dir, number):
    """Validate a complete pair and calculate comparisons without writing files."""
    full, full_images, full_meta, full_parameters = storage.load_run(model_dir, "full", number)
    sparse, sparse_images, sparse_meta, sparse_parameters = storage.load_run(model_dir, "sparse", number)
    if full_parameters != sparse_parameters:
        raise ValueError("Full and sparse rounds must use identical seeds and effective model parameters.")
    rows, references = [], {}
    reevaluation_sources = set()
    for dataset in SCENES:
        f, s, fm, sm = full[dataset], sparse[dataset], full_meta[dataset], sparse_meta[dataset]
        for key in ("split_sha256", "dataset_sha256", "evaluation_id", "evaluation_split", "eval_ids", "preview_image_id", "source_sha256", "reference_transform", "selection_protocol_id", "partition_sha256", "reference_sha256", "implementation_sha256"):
            if not fm.get(key) or fm[key] != sm.get(key):
                raise ValueError(f"Full/sparse evaluation conditions differ: {dataset}/{key}")
        provenance_pair = [meta.get("reevaluation") for meta in (fm, sm)]
        if any(item is not None for item in provenance_pair):
            if not all(isinstance(item, dict) and item.get("execution_kind") == "checkpoint_reevaluation"
                       for item in provenance_pair):
                raise ValueError("Cannot mix reconstruction and checkpoint re-evaluation results.")
            source_rounds = {item.get("source_round") for item in provenance_pair}
            if len(source_rounds) != 1 or None in source_rounds:
                raise ValueError("Paired re-evaluation must reuse the same source round.")
            reevaluation_sources.update(source_rounds)
        else:
            reevaluation_sources.add(None)
        if not set(sm["input_ids"]) <= set(fm["input_ids"]):
            raise ValueError("Sparse input IDs must be a subset of full input IDs.")
        if f["num_eval_images"] != s["num_eval_images"]:
            raise ValueError("Full and sparse must evaluate the same complete held-out set.")
        row = {key: f[key] for key in ("dataset", "evaluation_split", "num_eval_images", "preview_image_id")}
        for metric in storage.METRICS:
            row[f"full_{metric}"], row[f"sparse_{metric}"] = f[metric], s[metric]
            row[f"delta_{metric}"] = s[metric] - f[metric] if f[metric] is not None and s[metric] is not None else None
        rows.append(row)
        references[dataset], _ = reference_image(dataset, f["preview_image_id"], fm["reference_transform"])
    if len(reevaluation_sources) != 1:
        raise ValueError("All datasets must share reconstruction or re-evaluation provenance.")

    return rows, (full_images, sparse_images, references, full), full_parameters

def compare_runs(model_dir, number, reference_number):
    """Compare identical held-out support, separately for Full and Sparse."""
    rows = []
    for setting in storage.SETTINGS:
        current, _, current_meta, _ = storage.load_run(model_dir, setting, number)
        baseline, _, baseline_meta, _ = storage.load_run(model_dir, setting, reference_number)
        for scene in SCENES:
            for key in ("input_ids", "eval_ids", "evaluation_split", "dataset_sha256",
                        "reference_sha256", "reference_transform", "evaluation_id",
                        "selection_protocol_id", "partition_sha256"):
                if current_meta[scene].get(key) != baseline_meta[scene].get(key):
                    raise ValueError(f"Cross-run evaluation conditions differ: {setting}/{scene}/{key}")
            row = {"dataset": scene, "setting": setting,
                   "reference_run": reference_number, "current_run": number}
            for metric in storage.METRICS:
                old, new = baseline[scene][metric], current[scene][metric]
                row.update({f"reference_{metric}": old, f"current_{metric}": new,
                            f"delta_{metric}": None if old is None or new is None else new - old})
            rows.append(row)
    return rows


def evaluate_checkpoint(record, workspace):
    """Render a frozen scene without any training or held-out pose fitting."""
    import numpy as np
    import models
    from runtime import upstream_context, verify_source
    source = record["checkpoint_source"]
    for path, digest in source["sha256"].items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Checkpoint source changed: {path}")
    audit = json.loads(Path(source["evaluation"]).read_text())
    old_result = json.loads(Path(source["result"]).read_text())
    state = {key: audit[key] for key in ("poses_c2w", "reconstruction_diagnostics")}
    state.update({key: old_result["metrics"][key] for key in
                  ("initialization_seconds", "total_seconds", "peak_vram_gb")})
    upstream = verify_source(Path(record["upstream_dir"]), models.UPSTREAM_COMMIT, require_submodules=True)
    with upstream_context(upstream):
        model = models.load_checkpoint(record["parameters"], source["checkpoint"])
        ids = [Path(frame.info["name"]).stem for frame in model.scene.keyframes]
        if len(set(ids)) != len(ids) or set(ids) != set(state["poses_c2w"]):
            raise ValueError("Checkpoint keyframes differ from recorded training poses.")
        for frame, image_id in zip(model.scene.keyframes, ids):
            w2c = frame.get_Rt().detach().cpu().numpy().astype(float)
            if not np.allclose(np.linalg.inv(w2c), state["poses_c2w"][image_id], atol=3e-6, rtol=1e-6):
                raise ValueError("Checkpoint camera poses differ from the source audit.")
        return evaluate_scene(model, state, record, workspace)
