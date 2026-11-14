#!/usr/bin/env python3
"""Build the five-scene Part 1 publication from frozen completed-run records.

CPU only. No model loading, rendering, optimization, or network access.
With --source-root, audit source JSON and extract panels from saved PNG grids.
Without it, redraw charts/CSV from the bundled public_data.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

METHODS = ("colmap", "vggt", "omega", "da3")
LABELS = {"colmap": "COLMAP", "vggt": "VGGT", "omega": "VGGT-Omega", "da3": "DA3 (ray pose)"}
COLORS = {"colmap": "#2474A6", "vggt": "#D26936", "omega": "#27846C", "da3": "#8760A6"}
SCENES = ("re10k-1", "dl3dv-2", "waymo-405841", "mip360-counter", "mip360-stump")
SCENE_LABELS = dict(zip(SCENES, ("Re10K", "DL3DV", "Waymo", "Counter", "Stump")))
STEPS = [1000, 3000, 7000, 15000, 30000]
SUMMARY_FILES = ("outputs/part1-da3-comparison/summary.json", "outputs/part1-mip360-comparison/summary.json")
K_MODEL = "outputs/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose"
K_INIT = "initialization/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, label, atol=1e-7):
    if not np.isclose(a, b, rtol=1e-7, atol=atol):
        raise ValueError(f"Source disagreement: {label}: {a} != {b}")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def camera_errors(cameras, frames, alignment):
    train = [f for f in frames if f["split"] == "train"]
    expected = [f["name"] for f in train]
    if [c["name"] for c in cameras] != expected or alignment["fit_names"] != expected:
        raise ValueError("Camera coverage or train-only alignment names differ")
    pred = np.asarray([c["c2w"] for c in cameras], dtype=float)
    ref = np.asarray([f["c2w_ref"] for f in train], dtype=float)
    R, t = np.asarray(alignment["rotation"]), np.asarray(alignment["translation"])
    centers = alignment["scale"] * (pred[:, :3, 3] @ R.T) + t
    distances = np.linalg.norm(centers - ref[:, :3, 3], axis=1)
    radius = np.sqrt(np.mean(np.sum((ref[:, :3, 3] - ref[:, :3, 3].mean(0)) ** 2, axis=1)))
    rotations = np.transpose(ref[:, :3, :3], (0, 2, 1)) @ (R[None] @ pred[:, :3, :3])
    angles = np.degrees(np.arccos(np.clip((np.trace(rotations, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    pred_f = np.asarray([[c["K"][0][0] / c["width"], c["K"][1][1] / c["height"]] for c in cameras])
    ref_f = np.asarray([[f["K_ref"][0][0] / f["width"], f["K_ref"][1][1] / f["height"]] for f in train])
    result = {"nate_percent": float(100 * np.sqrt(np.mean(distances ** 2)) / radius),
              "rotation_mean_deg": float(angles.mean()),
              "focal_mean_absolute_relative_error_percent": float(100 * np.abs(pred_f / ref_f - 1).mean())}
    close(result["nate_percent"], 100 * alignment["ate_rmse_over_reference_rms_radius"], "nATE")
    close(result["rotation_mean_deg"], alignment["rotation_mean_deg"], "rotation")
    return result


def validation_rows(model, frames, scene, method):
    names = [f["name"] for f in frames if f["split"] == "val"]
    rows = []
    for step in STEPS:
        v = read(model / "validation" / f"iteration_{step}.json")
        if v["iteration"] != step or v["split"] != "val" or [r["name"] for r in v["views"]] != names:
            raise ValueError("Validation view/step mismatch")
        if not names:
            if v["psnr"] is not None or v["ssim"] is not None:
                raise ValueError("Mip360 has no validation split")
            continue
        for metric in ("psnr", "ssim"):
            close(v[metric], np.mean([r[metric] for r in v["views"]]), f"validation {metric}")
        rows.append({"scene": scene, "method": method, "iteration": step,
                     "psnr": v["psnr"], "ssim": v["ssim"],
                     "training_wall_excluding_validation_seconds": v["wall_excluding_validation_seconds"]})
    return rows


def load_run(root, source, recipe):
    paths = source["source_paths"]
    manifest = read(root / paths["manifest"])
    init = read(root / paths["initialization_status"])
    cameras = read(root / paths["cameras"])["cameras"]
    protocol = read(root / paths["training_protocol"])
    trained = read(root / paths["training_status"])
    metrics = read(root / paths["final_test_metrics"])
    if source["status"] != "complete" or source.get("errors") or init["status"] != "complete":
        raise ValueError("Incomplete source run")
    if trained["status"] != "complete" or trained["iteration"] != 30000:
        raise ValueError("Expected completed 30k training")
    for key, file in (("manifest_sha256", "manifest"), ("cameras_sha256", "cameras")):
        if protocol[key] != digest(root / paths[file]):
            raise ValueError("Training input changed: " + file)
    if protocol["seed"] != 42 or protocol.get("checkpoint") is not None or protocol["camera_optimization"]:
        raise ValueError("Training recipe differs")
    if recipe and any(protocol[k] != recipe[k] for k in ("optimization", "pipeline")):
        raise ValueError("Training optimization/pipeline settings differ")
    expected = [f["name"] for f in manifest["frames"] if f["split"] == "test"]
    if (metrics["split"] != "test" or metrics["iteration"] != 30000 or
        [r["name"] for r in metrics["per_view"]] != expected or metrics["view_count"] != len(expected)):
        raise ValueError("Fixed final test coverage differs")
    row = {"scene": source["scene"], "method": source["method"], "label": LABELS.get(source["method"], source["label"]),
           "seed": 42, "iterations": 30000, "test_view_count": len(expected)}
    for key in ("psnr", "ssim", "lpips_vgg"):
        close(metrics[key], np.mean([v[key] for v in metrics["per_view"]]), key)
        close(metrics[key], source["test_" + key], "summary " + key)
        row["test_" + key] = metrics[key]
    row.update(camera_errors(cameras, manifest["frames"], metrics["pose_alignment"]))
    for key in ("nate_percent", "rotation_mean_deg"):
        if key in source:
            close(row[key], source[key], "summary " + key)
    close(init["timing_seconds"]["total"], source["initialization_seconds"], "initialization time")
    close(trained["wall_seconds"], source["training_wall_seconds"], "training time")
    row.update(initialization_seconds=source["initialization_seconds"],
               training_wall_seconds=trained["wall_seconds"],
               init_plus_training_seconds=source["initialization_seconds"] + trained["wall_seconds"],
               initial_points=init["num_initial_points"], final_gaussians=metrics["gaussian_count"],
               registered_train_cameras=len(cameras), registration_rate=metrics["registration"]["registration_rate"],
               source_paths=paths)
    if row["registration_rate"] != 1:
        raise ValueError("Incomplete camera coverage")
    model = (root / paths["training_status"]).parent
    validation = validation_rows(model, manifest["frames"], source["scene"], source["method"])
    curve = [json.loads(s) for s in (model / "training_curve.jsonl").read_text().splitlines() if s.strip()]
    if [r["iteration"] for r in curve] != list(range(100, 30001, 100)):
        raise ValueError("Incomplete training curve")
    training = [{"scene": source["scene"], "method": source["method"],
                 **{k: r[k] for k in ("iteration", "loss", "l1", "wall_seconds")}} for r in curve]
    if not np.isfinite([[r["loss"], r["l1"], r["wall_seconds"]] for r in training]).all():
        raise ValueError("Nonfinite training curve")
    return row, validation, training, protocol


def extract_panel(root, source, expected_reference=None):
    """Invert only the documented first-row layout of p1_evaluate.py's PNG grid."""
    paths = source["source_paths"]
    manifest = read(root / paths["manifest"])
    frame = next(f for f in manifest["frames"] if f["split"] == "test")
    metrics = read(root / paths["final_test_metrics"])
    if metrics["per_view"][0]["name"] != frame["name"]:
        raise ValueError("Saved-grid first view differs")
    w = min(640, frame["width"])
    h = round(frame["height"] * w / frame["width"])
    path = (root / paths["final_test_metrics"]).with_name("comparison.png")
    with Image.open(path) as image:
        if image.size != (w * 3, (h + 28) * min(6, metrics["view_count"])):
            raise ValueError("Saved evaluation-grid layout differs")
        reference = image.convert("RGB").crop((0, 28, w, 28 + h))
        render = image.convert("RGB").crop((w, 28, 2 * w, 28 + h))
    if expected_reference is not None and not np.array_equal(reference, expected_reference):
        raise ValueError("Methods do not show the same reference image")
    return reference, render, {"name": frame["name"], "ordered_test_index": 0,
        "native_size": [frame["width"], frame["height"]], "saved_panel_size": [w, h],
        "saved_grid_path": path.relative_to(root).as_posix(), "per_view_psnr": metrics["per_view"][0]["psnr"]}


def render_grid(root, sources, out, scene, title=None):
    references, images, selected = [], [], []
    for source in sources:
        ref, pred, selection = extract_panel(root, source, references[0] if references else None)
        references.append(ref); images.append(pred); selected.append(selection)
    labels = ["Reference"] + [LABELS.get(s["method"], s["label"]) for s in sources]
    images.insert(0, references[0])
    fig, axes = plt.subplots(2, len(images), figsize=(3.3 * len(images), 6.7), squeeze=False)
    for j, (image, label) in enumerate(zip(images, labels)):
        w, h = image.size
        box = (round(w * .25), round(h * .25), round(w * .75), round(h * .75))
        axes[0, j].imshow(image)
        axes[0, j].add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                     fill=False, edgecolor="#F4D35E", linewidth=1.8))
        score = "" if j == 0 else f"\nPSNR {selected[j-1]['per_view_psnr']:.2f} dB"
        axes[0, j].set_title(label + score, fontsize=12, pad=10)
        axes[1, j].imshow(image.crop(box), interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_axis_off()
    fig.suptitle(title or f"{SCENE_LABELS[scene]} | fixed first test view: {selected[0]['name']}", fontsize=16, y=.99)
    fig.text(.5, .025, "Same view and central 25–75% crop for every method. Saved final PNGs; display resize only.\n"
             "PSNR labels use the original floating-point evaluation, not these display panels.", ha="center", fontsize=10, color="#4C5664")
    fig.subplots_adjust(left=.015, right=.985, top=.88, bottom=.12, wspace=.04, hspace=.10)
    fig.savefig(out, dpi=160, facecolor="white"); plt.close(fig)
    return {"scene": scene, "view_name": selected[0]["name"], "selection": "First test view in frozen manifest order; independent of scores",
            "crop_fraction_xyxy": [.25, .25, .75, .75], "panels": selected,
            "panel_extraction": "p1_evaluate.py first row: reference=(0,28,w,28+h), render=(w,28,2w,28+h); w=min(640,native_width)"}


def collect(root, out):
    sources, audited_hashes = [], 0
    for name in SUMMARY_FILES:
        summary = read(root / name)
        if summary["complete_runs"] != summary["expected_runs"]:
            raise ValueError("Summary has incomplete runs")
        for p, expected in summary["input_sha256"].items():
            path = root / p.replace("\\", "/")
            if not path.exists():
                # Registration is also recorded in each authoritative metrics JSON.
                if path.name != "registration.json":
                    raise FileNotFoundError(path)
                continue
            if digest(path) != expected:
                raise ValueError("Summary input changed: " + p)
            audited_hashes += 1
        sources.extend(summary["runs"])
    lookup = {(r["scene"], r["method"]): r for r in sources}
    if set(lookup) != {(s, m) for s in SCENES for m in METHODS} or len(sources) != 20:
        raise ValueError("Expected exactly 20 formal main runs")
    bundle = {"schema_version": 1, "policy": {
        "scope": "Five scenes x four default RGB-only initialization pipelines; one seed, final 30000 steps. Plus only the Re10K reference-K diagnostic.",
        "main_methods": "COLMAP includes its normal mapping/BA; learned baselines are feed-forward, without post-hoc BA. DA3 uses the explicit ray-pose configuration.",
        "timing": "Recorded initialization total + training wall time; excludes final evaluation and GPU admission waiting. DA3 initialization excludes preflight/staging. Training includes its recorded validation overhead. These are pipeline wall times, not pure kernel speed.",
        "camera_errors": "All registered training cameras; one global train-fitted Sim3. nATE = 100 * camera-center RMSE / reference-center RMS radius. Rotation = mean aligned geodesic angle. Focal = mean absolute relative error of width/height-normalized fx/fy (percent).",
        "reference": "Course camera references; Waymo uses the documented v3 metadata correction. Mip360 references are supplied COLMAP estimates, not independent sensor ground truth.",
        "curves": "Course validation means at fixed 1k/3k/7k/15k/30k; elapsed time is initialization plus training wall time excluding validation. Mip360 has no validation: show raw per-sampled-view training objective recorded each 100 steps and an 11-sample rolling median for display.",
        "visuals": "Existing final evaluation PNG grids only; first frozen test view and identical central crop; no new GPU rendering or selection by quality.",
        "limitations": "Single scene per course source and two Mip360 scenes; one seed. Method-native point counts/preprocessing differ. No inference of dataset-wide superiority or intrinsic-error causality from correlations."},
        "runs": [], "course_validation": [], "mip360_training": [], "visual_selection": []}
    recipe = None
    for scene in SCENES:
        for method in METHODS:
            r, val, training, recipe = load_run(root, lookup[scene, method], recipe)
            bundle["runs"].append(r)
            bundle["course_validation"].extend(val)
            if scene.startswith("mip360"):
                bundle["mip360_training"].extend(training)
        bundle["visual_selection"].append(render_grid(root, [lookup[scene, m] for m in METHODS],
            out / "renders" / f"{scene}.png", scene))
    baseline_source = lookup["re10k-1", "vggt"]
    baseline = next(r for r in bundle["runs"] if r["scene"] == "re10k-1" and r["method"] == "vggt")
    k_metrics = read(root / K_MODEL / "evaluation/test_30000/metrics.json")
    k_protocol = read(root / K_MODEL / "training_protocol.json")
    context = k_protocol["initialization_context"]
    if (context["kind"] != "camera-depth-oracle" or context["variant"] != "ref-k-pred-pose" or
        context["reference_usage"] != {"training_K": True, "training_pose": False, "heldout_fit_or_optimization": False} or
        context["evaluation_alignment_policy"] != "normal_train_fit"):
        raise ValueError("Incorrect reference-K diagnostic")
    k_status = read(root / K_INIT / "status.json")
    # This CPU preparation is not the original network's end-to-end initialization time.
    k_source = {"scene": "re10k-1", "method": "reference_k", "label": "VGGT + reference K", "status": "complete", "errors": [],
        "source_paths": {"manifest": baseline_source["source_paths"]["manifest"],
                         "initialization_status": K_INIT + "/status.json", "cameras": K_INIT + "/cameras.json",
                         "training_protocol": K_MODEL + "/training_protocol.json", "training_status": K_MODEL + "/training_status.json",
                         "final_test_metrics": K_MODEL + "/evaluation/test_30000/metrics.json"},
        **{"test_" + k: k_metrics[k] for k in ("psnr", "ssim", "lpips_vgg")}}
    # Its prepared sidecar has no inference timing; validate and read explicit formal records directly.
    frames = read(root / baseline_source["source_paths"]["manifest"])["frames"]
    k_cameras = read(root / K_INIT / "cameras.json")["cameras"]
    k_trained = read(root / K_MODEL / "training_status.json")
    if k_trained["status"] != "complete" or k_trained["iteration"] != 30000:
        raise ValueError("Reference-K training incomplete")
    if (k_metrics["initialization_context"] != context or k_protocol["optimization"] != recipe["optimization"] or
        k_protocol["pipeline"] != recipe["pipeline"] or k_protocol["seed"] != 42 or
        k_protocol.get("checkpoint") is not None or k_protocol["camera_optimization"]):
        raise ValueError("Reference-K protocol mismatch")
    for field, path in (("manifest_sha256", root / baseline_source["source_paths"]["manifest"]),
                        ("cameras_sha256", root / K_INIT / "cameras.json")):
        if k_protocol[field] != digest(path):
            raise ValueError("Reference-K input hash changed")
    if k_metrics["split"] != "test" or k_metrics["iteration"] != 30000 or [v["name"] for v in k_metrics["per_view"]] != [f["name"] for f in frames if f["split"] == "test"]:
        raise ValueError("Reference-K final test mismatch")
    k_row = {"scene": "re10k-1", "method": "reference_k", "label": "VGGT + reference K", "seed": 42, "iterations": 30000,
             **{"test_" + k: k_metrics[k] for k in ("psnr", "ssim", "lpips_vgg")},
             **camera_errors(k_cameras, frames, k_metrics["pose_alignment"]),
             "initial_points": k_status["num_initial_points"], "source_paths": k_source["source_paths"]}
    for key in ("psnr", "ssim", "lpips_vgg"):
        close(k_metrics[key], np.mean([v[key] for v in k_metrics["per_view"]]), "reference-K " + key)
    for c, f in zip(k_cameras, [f for f in frames if f["split"] == "train"]):
        if c["K"] != f["K_ref"]:
            raise ValueError("Reference-K arm does not use exact reference K")
    bundle["k_only"] = {"policy": "Original VGGT depth samples and predicted poses retained; source samples re-backprojected with reference training K before step zero. Same 100k sample IDs/RGB, new consistent XYZ. VGGT itself is not conditioned on K. Original baseline training reused; new arm trains 30k. No test-camera fitting. Not an RGB-only method or a timing comparison.",
        "runs": [baseline, k_row],
        "validation": [v for v in bundle["course_validation"] if v["scene"] == "re10k-1" and v["method"] == "vggt"] +
                      validation_rows(root / K_MODEL, frames, "re10k-1", "reference_k"),
        "visual_selection": render_grid(root, [baseline_source, k_source], out / "renders/k_only_re10k-1.png", "re10k-1",
            title="Re10K | predicted poses and depth, with reference training K")}
    bundle["source_audit"] = {"completed_main_runs": 20, "verified_existing_summary_input_hashes": audited_hashes,
        "registration_source": "Each final metrics.json registration record, plus exact initialized training-camera name coverage",
        "test_means_recomputed": True, "camera_diagnostics_recomputed": True, "matching_3dgs_optimization_verified": True,
        "stage_images": "Existing published three-method course stage figures only. No DA3 stage PNGs were saved; no new renders were run."}
    return bundle


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E4E8EC", "grid.linewidth": .7,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def finish(fig, path, title, footer=None):
    fig.suptitle(title, fontsize=16, y=.99)
    fig.tight_layout(rect=(0, .08 if footer else .04, 1, .92))
    if footer:
        fig.text(.5, .015, footer, ha="center", fontsize=9, color="#4C5664")
    fig.savefig(path, dpi=180); plt.close(fig)


def grouped(bundle, out, file, metrics, title, footer):
    fig, axes = plt.subplots(1, len(metrics), figsize=(15.5, 4.9))
    lookup = {(r["scene"], r["method"]): r for r in bundle["runs"]}
    for ax, (key, label) in zip(axes, metrics):
        x = np.arange(len(SCENES))
        for i, method in enumerate(METHODS):
            ax.bar(x + (i - 1.5) * .19, [lookup[s, method][key] for s in SCENES], width=.18,
                   color=COLORS[method], label=LABELS[method])
        ax.set_xticks(x, [SCENE_LABELS[s] for s in SCENES]); ax.tick_params(axis="x", labelsize=9)
        ax.set_title(label); ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, frameon=False)
    finish(fig, out / file, title, footer)


def figures(bundle, out):
    grouped(bundle, out, "main_quality.png", [("test_psnr", "PSNR (dB) ↑"), ("test_ssim", "SSIM ↑"),
        ("test_lpips_vgg", "LPIPS-VGG ↓")], "Final held-out rendering quality | 30,000 steps",
        "Four default initialization pipelines; one seed per scene. Mip360 uses fixed LLFF holdout; course scenes use fixed test splits.")
    grouped(bundle, out, "main_camera_errors.png", [("focal_mean_absolute_relative_error_percent", "Focal mean absolute relative error (%) ↓"),
        ("rotation_mean_deg", "Mean aligned rotation error (deg) ↓"), ("nate_percent", "Normalized camera-center RMSE (%) ↓")],
        "Initialization camera diagnostics | training cameras only",
        "One global train-fitted Sim3. Reference cameras are dataset/course estimates; nATE is normalized, not meters.")
    grouped(bundle, out, "main_time.png", [("initialization_seconds", "Initialization wall time (s)"),
        ("training_wall_seconds", "3DGS training wall time (s)"), ("init_plus_training_seconds", "Initialization + training (s)")],
        "Recorded pipeline time | common 30,000-step training",
        "Final evaluation and GPU waiting excluded. DA3 initialization excludes preflight/staging; training includes recorded validation overhead.")
    for xkey, file, xlabel in [("iteration", "course_validation_steps.png", "Training iteration"),
        ("init_plus_training_excluding_validation_seconds", "course_validation_time.png", "Initialization + training, excluding validation (s)")]:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
        for ax, scene in zip(axes, SCENES[:3]):
            for method in METHODS:
                rows = [v for v in bundle["course_validation"] if v["scene"] == scene and v["method"] == method]
                ax.plot([v[xkey] for v in rows], [v["psnr"] for v in rows], "o-", ms=4, lw=1.8, color=COLORS[method], label=LABELS[method])
            ax.set(title=SCENE_LABELS[scene], xlabel=xlabel, ylabel="Validation PSNR (dB)")
            ax.set_xlim(left=0)
            if xkey == "iteration":
                ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
            else:
                ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, frameon=False)
        finish(fig, out / file, "Course scenes | validation at fixed checkpoints", "Means over each scene's fixed validation views; no test-based checkpoint selection.")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, scene in zip(axes, SCENES[3:]):
        for method in METHODS:
            rows = [r for r in bundle["mip360_training"] if r["scene"] == scene and r["method"] == method]
            x = np.asarray([r["iteration"] for r in rows]); y = np.asarray([r["loss"] for r in rows])
            median = [np.median(y[max(0, i-5):min(len(y), i+6)]) for i in range(len(y))]
            ax.plot(x, y, color=COLORS[method], alpha=.16, lw=.65)
            ax.plot(x, median, color=COLORS[method], lw=1.7, label=LABELS[method])
        ax.set(title=SCENE_LABELS[scene], xlabel="Training iteration", ylabel="Sampled-view training objective")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .92), ncol=4, frameon=False)
    finish(fig, out / "mip360_training_loss.png", "Mip360 | training objective, not held-out quality",
           "Faint: raw 100-step samples. Bold: centered 11-sample rolling median (display only). No validation split exists.")
    rows = bundle["k_only"]["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7))
    for ax, key, title in zip(axes, ("test_psnr", "test_ssim", "test_lpips_vgg"), ("Test PSNR (dB) ↑", "Test SSIM ↑", "Test LPIPS-VGG ↓")):
        values = [r[key] for r in rows]
        bars = ax.bar(["Original VGGT", "+ reference K"], values, color=[COLORS["vggt"], "#3155A4"], width=.6)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11); ax.set_title(title); ax.set_ylim(0, max(values)*1.2)
    finish(fig, out / "k_only_metrics.png", "Re10K | reference training intrinsics before step zero",
           "Same predicted depth samples and poses; consistent point re-backprojection. Reference-assisted diagnostic, not RGB-only inference.")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, metric in zip(axes, ("psnr", "ssim")):
        for method, label, color in (("vggt", "Original VGGT", COLORS["vggt"]), ("reference_k", "+ reference K", "#3155A4")):
            values = [v for v in bundle["k_only"]["validation"] if v["method"] == method]
            ax.plot([v["iteration"] for v in values], [v[metric] for v in values], "o-", color=color, label=label)
        ax.set(xlabel="Training iteration", ylabel="Validation " + ("PSNR (dB)" if metric == "psnr" else "SSIM"))
        ax.legend(frameon=False)
    finish(fig, out / "k_only_validation.png", "Re10K | original VGGT vs reference-K initialization",
           "Fixed validation checkpoints; baseline result reused after initialization-equivalence audit. Both use the same 30k 3DGS recipe.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source-root", type=Path)
    inputs.add_argument("--data", type=Path, help="Portable public_data.json input; defaults to this repository's bundled data")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "part1/results/extended")
    args = parser.parse_args()
    out = args.output_root.resolve(); (out / "renders").mkdir(parents=True, exist_ok=True)
    style()
    bundled_data = Path(__file__).resolve().parents[1] / "part1/results/extended/public_data.json"
    bundle = collect(args.source_root.resolve(), out) if args.source_root else read(args.data or bundled_data)
    init_times = {(r["scene"], r["method"]): r["initialization_seconds"] for r in bundle["runs"]}
    bundle["course_validation"] = [dict(v, init_plus_training_excluding_validation_seconds=
        init_times[v["scene"], v["method"]] + v["training_wall_excluding_validation_seconds"])
        for v in bundle["course_validation"]]
    bundle["policy"]["curves"] = ("Course validation means at fixed 1k/3k/7k/15k/30k; time axis is recorded initialization total plus "
        "elapsed training wall time excluding validation. GPU admission waiting is excluded; DA3 initialization excludes preflight/staging. "
        "Mip360 has no validation: show raw per-sampled-view training objective recorded each 100 steps and an 11-sample rolling median for display.")
    write_json(out / "public_data.json", bundle)
    fields = [k for k in bundle["runs"][0] if k != "source_paths"]
    write_csv(out / "summary.csv", bundle["runs"], fields)
    write_csv(out / "course_validation.csv", bundle["course_validation"])
    write_csv(out / "mip360_training.csv", bundle["mip360_training"])
    k_fields = [k for k in bundle["k_only"]["runs"][1] if k != "source_paths"]
    write_csv(out / "k_only.csv", bundle["k_only"]["runs"], k_fields)
    write_csv(out / "k_only_validation.csv", bundle["k_only"]["validation"])
    figures(bundle, out)
    print(json.dumps({"main_runs": len(bundle["runs"]), "course_validation_rows": len(bundle["course_validation"]),
        "mip360_training_rows": len(bundle["mip360_training"]), "reference_k_runs": len(bundle["k_only"]["runs"]),
        "output": str(out)}))


if __name__ == "__main__":
    main()
