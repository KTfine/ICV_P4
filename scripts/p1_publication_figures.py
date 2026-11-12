#!/usr/bin/env python3
"""Build the final Part 1 scientific tables and figures, using CPU only.

From the experiment workspace:
  python scripts/p1_publication_figures.py --root . --out publication/ICV_P4/part1/results
From the published lightweight measurements (no images, GPU, or model needed):
  python scripts/p1_publication_figures.py --from-data part1/results/metrics/publication_data.json --out /tmp/p1-figures

Dependencies: numpy, matplotlib.  The compact input bundle includes measured
per-view test scores, validation snapshots, sampled training logs, and camera
matrices. Tables and plots are recomputed from those observations. Runtime and
point counts are recorded measurements, not simulated estimates.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

# This script never imports Torch or initializes a GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "4"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

METHODS = ("colmap", "vggt", "omega")
LABELS = {"colmap": "COLMAP", "vggt": "VGGT", "omega": "VGGT-Omega"}
COLORS = {"colmap": "#2474B5", "vggt": "#D66B24", "omega": "#269279"}
SCENES = (
    ("re10k-1", "Re10k-1", "part1-re10k-v2", "part1-re10k-v2"),
    ("waymo-405841", "Waymo-405841", "part1-waymo-v3", "part1-waymo-v2"),
    ("dl3dv-2", "DL3DV-2", "part1-dl3dv-v2", "part1-dl3dv-v2"),
)
DEFINITIONS = {
    "test_metrics": "Arithmetic mean of per-view scores on the fixed held-out test split at 30,000 iterations. LPIPS uses VGG. No test-based checkpoint selection.",
    "validation": "Only the five measured checkpoints (1k, 3k, 7k, 15k, 30k); connecting lines are visual guides, not extra observations.",
    "validation_time": "Initialization wall seconds + validation snapshot wall_seconds, including validation completed up to that snapshot. Excludes shared preparation, guard/queue waits and final test evaluation.",
    "efficiency": "Recorded initialization and completed 3DGS training wall times. The final test evaluation time is reported separately in the table. These are individual runs, not repeated timing benchmarks.",
    "nate_percent": "100 * sqrt(mean_i ||s R C_pred_i + t - C_ref_i||^2) / sqrt(mean_i ||C_ref_i - mean(C_ref)||^2). One saved global train-only similarity alignment, using each run's registered training cameras.",
    "rotation_mean_deg": "Mean arccos((trace(R_ref_i^T R_align R_pred_i)-1)/2), in degrees; cosine clipped to [-1,1]. The same global alignment as nATE is used.",
    "focal_absolute_relative_error_percent": "100/(2N) * sum_i (abs((fx_pred_i/W_pred_i)/(fx_ref_i/W_ref_i)-1) + abs((fy_pred_i/H_pred_i)/(fy_ref_i/H_ref_i)-1)). Thus fx/fy are averaged after taking absolute relative errors; opposite signed errors do not cancel.",
    "focal_signed_relative_error_percent": "Per-axis mean of 100 * (normalized predicted focal length / normalized reference focal length - 1). Supplementary diagnostic, distinct from mean absolute relative error.",
    "camera_reference": "Course-provided reference cameras, not independently authenticated sensor ground truth. Reference translation units are not assumed to be meters. Waymo uses the corrected v3 reference and v2 initialization.",
    "gaussians": "Measured Gaussian count sampled every 100 training iterations; initial point count added at step zero. Densification/pruning changes the count during training.",
    "memory": "Torch allocator peak allocated bytes, not full GPU/device memory. Unavailable values remain null/blank, never zero.",
    "interpretation": "Three scenes, one seed (42), one completed run per method/scene. Pose, focal, and rendering associations are diagnostic rather than causal ablations. Unequal method-native initial point counts and preprocessing are part of the compared initialization pipelines.",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               indent=None if compact else 2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require_close(actual, expected, label, atol=1e-8):
    if not np.isclose(actual, expected, rtol=1e-7, atol=atol):
        raise ValueError(f"Inconsistent {label}: recomputed {actual}, recorded {expected}")


def collect(root):
    bundle = {"schema_version": 1, "seed": 42, "final_iteration": 30000,
              "definitions": DEFINITIONS, "scenes": [], "runs": []}
    for scene, label, final_version, init_version in SCENES:
        manifest = read_json(root / "data" / final_version / scene / "scene.json")
        refs = {frame["name"]: frame for frame in manifest["frames"]}
        summary_path = Path("outputs") / final_version / "report/summary.json"
        summary = read_json(root / summary_path)
        bundle["scenes"].append({"scene": scene, "label": label,
            "width": manifest["width"], "height": manifest["height"],
            "split_counts": manifest["split_counts"],
            "source_data": f"data/{final_version}/{scene}/scene.json",
            "source_summary": summary_path.as_posix(),
            "initialization_version": init_version, "final_version": final_version})
        for method in METHODS:
            source = next(row for row in summary["runs"] if row["scene"] == scene and row["method"] == method)
            if source["status"] != "complete" or source["training_iteration"] != 30000:
                raise ValueError(f"Not a final completed run: {scene}/{method}")
            if source.get("errors"):
                raise ValueError(f"Unresolved source errors: {scene}/{method}: {source['errors']}")
            run_dir = root / "outputs" / final_version / scene / method
            init_dir = root / "initialization" / init_version / scene / method
            cameras = {cam["name"]: cam for cam in read_json(init_dir / "cameras.json")["cameras"]}
            alignment = read_json(run_dir / "alignment.json")
            camera_observations = []
            for name in alignment["fit_names"]:
                cam, ref = cameras[name], refs[name]
                if ref["split"] != "train":
                    raise ValueError(f"Non-training camera used for alignment: {scene}/{name}")
                camera_observations.append({"name": name, "frame_id": ref["frame_id"],
                    "pred_size": [cam["width"], cam["height"]], "ref_size": [ref["width"], ref["height"]],
                    "pred_K": cam["K"], "ref_K": ref["K_ref"],
                    "pred_c2w": cam["c2w"], "ref_c2w": ref["c2w_ref"]})
            test = read_json(run_dir / "evaluation/test_30000/metrics.json")
            if test["iteration"] != 30000 or test["split"] != "test":
                raise ValueError("Unexpected final evaluation")
            expected_test = {name for name, frame in refs.items() if frame["split"] == "test"}
            if {row["name"] for row in test["per_view"]} != expected_test:
                raise ValueError(f"Test split mismatch: {scene}/{method}")
            validation = [read_json(path) for path in (run_dir / "validation").glob("iteration_*.json")]
            validation.sort(key=lambda row: row["iteration"])
            if [row["iteration"] for row in validation] != [1000, 3000, 7000, 15000, 30000]:
                raise ValueError(f"Unexpected validation schedule: {scene}/{method}")
            expected_val = {name for name, frame in refs.items() if frame["split"] == "val"}
            for row in validation:
                if {view["name"] for view in row["views"]} != expected_val:
                    raise ValueError(f"Validation split mismatch: {scene}/{method}")
            training = [json.loads(line) for line in (run_dir / "training_curve.jsonl").read_text().splitlines() if line.strip()]
            if [row["iteration"] for row in training] != list(range(100, 30001, 100)):
                raise ValueError(f"Incomplete training curve: {scene}/{method}")
            # Only scalar final results are retained; no private/server paths or old debugging history.
            recorded = {key: value for key, value in source.items()
                        if value is None or isinstance(value, (int, float, bool, str))}
            bundle["runs"].append({"scene": scene, "method": method, "recorded": recorded,
                "test_views": test["per_view"], "validation": validation, "training": training,
                "alignment": {key: alignment[key] for key in ("scale", "rotation", "translation", "method")},
                "camera_observations": camera_observations})
    return bundle


def derive(bundle):
    rows, camera_rows, validation_rows, training_rows, test_rows = [], [], [], [], []
    for run in bundle["runs"]:
        scene, method, recorded = run["scene"], run["method"], run["recorded"]
        tag = {"scene": scene, "method": method}
        row = {**tag, "seed": bundle["seed"], "iterations": bundle["final_iteration"],
               "test_view_count": len(run["test_views"])}
        for metric in ("psnr", "ssim", "lpips_vgg"):
            row["test_" + metric] = float(np.mean([view[metric] for view in run["test_views"]]))
            require_close(row["test_" + metric], recorded["test_" + metric], f"{scene}/{method}/{metric}")
        test_rows.extend({**tag, **view} for view in run["test_views"])
        obs = run["camera_observations"]
        pred = np.asarray([cam["pred_c2w"] for cam in obs], dtype=float)
        ref = np.asarray([cam["ref_c2w"] for cam in obs], dtype=float)
        a = run["alignment"]
        rotation, translation = np.asarray(a["rotation"]), np.asarray(a["translation"])
        centers = a["scale"] * (pred[:, :3, 3] @ rotation.T) + translation
        errors = np.linalg.norm(centers - ref[:, :3, 3], axis=1)
        radius = np.sqrt(np.mean(np.sum((ref[:, :3, 3] - ref[:, :3, 3].mean(axis=0)) ** 2, axis=1)))
        residual = np.transpose(ref[:, :3, :3], (0, 2, 1)) @ (rotation[None] @ pred[:, :3, :3])
        rot_errors = np.degrees(np.arccos(np.clip((np.trace(residual, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        pred_f = np.asarray([[cam["pred_K"][0][0] / cam["pred_size"][0], cam["pred_K"][1][1] / cam["pred_size"][1]] for cam in obs])
        ref_f = np.asarray([[cam["ref_K"][0][0] / cam["ref_size"][0], cam["ref_K"][1][1] / cam["ref_size"][1]] for cam in obs])
        focal = 100 * (pred_f / ref_f - 1)
        row.update({"registered_train_cameras": len(obs), "requested_train_cameras": recorded["requested_train_cameras"],
            "registration_rate": len(obs) / recorded["requested_train_cameras"],
            "ate_rmse_reference_units": float(np.sqrt(np.mean(errors ** 2))),
            "nate_percent": float(100 * np.sqrt(np.mean(errors ** 2)) / radius),
            "rotation_mean_deg": float(rot_errors.mean()), "rotation_median_deg": float(np.median(rot_errors)),
            "focal_mean_absolute_relative_error_percent": float(np.abs(focal).mean()),
            "fx_mean_absolute_relative_error_percent": float(np.abs(focal[:, 0]).mean()),
            "fy_mean_absolute_relative_error_percent": float(np.abs(focal[:, 1]).mean()),
            "fx_mean_signed_relative_error_percent": float(focal[:, 0].mean()),
            "fy_mean_signed_relative_error_percent": float(focal[:, 1].mean())})
        require_close(row["nate_percent"], recorded["ate_rmse_over_reference_rms_radius"] * 100, "nATE")
        require_close(row["rotation_mean_deg"], recorded["rotation_mean_deg"], "rotation")
        require_close(row["ate_rmse_reference_units"], recorded["ate_rmse_reference_units"], "ATE")
        for i, cam in enumerate(obs):
            camera_rows.append({**tag, "name": cam["name"], "frame_id": cam["frame_id"],
                "translation_error_reference_units": float(errors[i]),
                "translation_error_over_reference_radius_percent": float(100 * errors[i] / radius),
                "rotation_error_deg": float(rot_errors[i]),
                "fx_pred_normalized": float(pred_f[i, 0]), "fy_pred_normalized": float(pred_f[i, 1]),
                "fx_ref_normalized": float(ref_f[i, 0]), "fy_ref_normalized": float(ref_f[i, 1]),
                "fx_signed_relative_error_percent": float(focal[i, 0]), "fy_signed_relative_error_percent": float(focal[i, 1]),
                "focal_mean_absolute_relative_error_percent": float(np.abs(focal[i]).mean())})
        for key in ("initial_points", "final_gaussians", "initialization_seconds", "training_wall_seconds",
                    "training_validation_seconds", "evaluation_seconds", "initialization_peak_allocated_bytes",
                    "training_peak_allocated_bytes"):
            row[key] = recorded[key]
        row["init_plus_training_seconds"] = row["initialization_seconds"] + row["training_wall_seconds"]
        for snap in run["validation"]:
            psnr = float(np.mean([view["psnr"] for view in snap["views"]]))
            ssim = float(np.mean([view["ssim"] for view in snap["views"]]))
            require_close(psnr, snap["psnr"], "validation PSNR")
            require_close(ssim, snap["ssim"], "validation SSIM")
            validation_rows.append({**tag, "iteration": snap["iteration"], "view_count": len(snap["views"]),
                "psnr": psnr, "ssim": ssim, "training_elapsed_seconds": snap["wall_seconds"],
                "init_plus_training_elapsed_seconds": recorded["initialization_seconds"] + snap["wall_seconds"],
                "gaussian_count": snap["gaussian_count"]})
        training_rows.extend({**tag, **sample} for sample in run["training"])
        if run["training"][-1]["gaussian_count"] != row["final_gaussians"]:
            raise ValueError(f"Gaussian count mismatch: {scene}/{method}")
        rows.append(row)
    if len(rows) != 9:
        raise ValueError("Expected exactly the nine final runs")
    return rows, camera_rows, validation_rows, training_rows, test_rows


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B8BFC7",
        "text.color": "#233041", "axes.labelcolor": "#233041", "xtick.color": "#455467",
        "ytick.color": "#455467", "grid.color": "#DCE2E8", "grid.alpha": 0.7,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, path, title, note, *, legend=True):
    fig.suptitle(title, y=.99, fontsize=15, fontweight="semibold")
    if legend:
        handles = [Line2D([0], [0], color=COLORS[m], marker="o", lw=2, markersize=4, label=LABELS[m]) for m in METHODS]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .92), ncol=3, frameon=False)
    fig.text(.5, .025, note, ha="center", va="bottom", fontsize=8.5, color="#5F6B78")
    fig.tight_layout(rect=(0, .09, 1, .82 if legend else .88), w_pad=2.1)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)


def grouped_bars(ax, rows, key, ylabel, decimals=2):
    x = np.arange(3)
    for j, method in enumerate(METHODS):
        values = [next(row[key] for row in rows if row["scene"] == scene and row["method"] == method) for scene, *_ in SCENES]
        bars = ax.bar(x + (j - 1) * .25, values, width=.22, color=COLORS[method], zorder=3)
        ax.bar_label(bars, labels=[f"{value:.{decimals}f}" for value in values], padding=3, fontsize=6.8)
    ax.set_xticks(x, [label for _, label, *_ in SCENES], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", zorder=0)
    ax.set_ylim(0, max(row[key] for row in rows) * 1.22)


def plot_all(out, rows, camera_rows, validation_rows, training_rows):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4))
    for ax, key, title, digits in zip(axes, ("test_psnr", "test_ssim", "test_lpips_vgg"),
                                      ("PSNR (dB), higher is better", "SSIM, higher is better", "LPIPS-VGG, lower is better"), (2, 3, 3)):
        grouped_bars(ax, rows, key, title, digits)
    save(fig, out / "metrics/test_metrics", "Novel-view quality at 30,000 iterations",
         "Fixed test views; arithmetic means over images. One scene per dataset, seed 42.")

    for time_axis in (False, True):
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5), sharey=True)
        for ax, (scene, label, *_) in zip(axes, SCENES):
            ax.set_title(label)
            for method in METHODS:
                data = [row for row in validation_rows if row["scene"] == scene and row["method"] == method]
                x = [row["init_plus_training_elapsed_seconds"] / 60 if time_axis else row["iteration"] / 1000 for row in data]
                ax.plot(x, [row["psnr"] for row in data], "-o", color=COLORS[method], markersize=4, lw=1.9)
            ax.set_xlabel("Initialization + training elapsed (min)" if time_axis else "Training iterations (thousands)")
            ax.set_xlim(left=0)
            ax.grid()
        axes[0].set_ylabel("Validation PSNR (dB)")
        save(fig, out / ("curves/validation_psnr_time" if time_axis else "curves/validation_psnr_steps"),
             "Validation convergence including initialization time" if time_axis else "Validation convergence under a fixed iteration budget",
             "Five measured checkpoints; line segments are guides. Time includes validation; excludes preparation, waits, and final test evaluation.")

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.9))
    for column, (scene, label, *_) in enumerate(SCENES):
        init_ax, ax = axes[:, column]
        subset = [next(row for row in rows if row["scene"] == scene and row["method"] == method) for method in METHODS]
        init = np.asarray([row["initialization_seconds"] / 60 for row in subset])
        train = np.asarray([row["training_wall_seconds"] / 60 for row in subset])
        init_ax.barh(range(3), init * 60, color=[COLORS[m] for m in METHODS])
        for j, value in enumerate(init * 60):
            init_ax.text(value, j, f"  {value:.1f}", va="center", fontsize=9)
        init_ax.set_yticks(range(3), [LABELS[m] for m in METHODS])
        init_ax.invert_yaxis()
        init_ax.set_xlim(0, max(init * 60) * 1.24)
        init_ax.set_title(label)
        init_ax.set_xlabel("Initialization alone (s)")
        init_ax.set_axisbelow(True)
        init_ax.grid(axis="x")
        ax.barh(range(3), init, color="#BFCAD4", edgecolor="white", label="Initialization")
        ax.barh(range(3), train, left=init, color=[COLORS[m] for m in METHODS], label="3DGS training")
        for j, (a, b) in enumerate(zip(init, train)):
            ax.text(a + b, j, f"  {a + b:.2f}", va="center", fontsize=9)
        ax.set_yticks(range(3), [LABELS[m] for m in METHODS])
        ax.invert_yaxis()
        ax.set_xlim(0, max(init + train) * 1.20)
        ax.set_xlabel("Initialization + 3DGS training (min)")
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    save(fig, out / "metrics/efficiency", "Measured runtime to the final trained model",
         "Top: initialization alone. Bottom: gray initialization + colored training. Preparation, waits, and final test evaluation excluded.", legend=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5))
    for ax, key, label in zip(axes, ("nate_percent", "rotation_mean_deg", "focal_mean_absolute_relative_error_percent"),
        ("Normalized ATE (% of reference radius)", "Mean rotation error (degrees)", "Mean absolute focal relative error (%)")):
        grouped_bars(ax, rows, key, label)
    save(fig, out / "cameras/camera_errors", "Initialization cameras relative to the supplied reference",
         "Registered training cameras only; one global similarity alignment. Focal error averages |fx relative error| and |fy relative error|.")

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5), sharey=True)
    for ax, (scene, label, *_) in zip(axes, SCENES):
        for method in METHODS:
            data = sorted([row for row in camera_rows if row["scene"] == scene and row["method"] == method], key=lambda row: row["frame_id"])
            ax.plot([row["frame_id"] for row in data], [row["focal_mean_absolute_relative_error_percent"] for row in data], color=COLORS[method], lw=1.4)
        ax.set(title=label, xlabel="Original frame ID", ylim=(0, None))
        ax.grid()
    axes[0].set_ylabel("Per-camera mean absolute focal error (%)")
    axes[0].set_ylim(0, max(row["focal_mean_absolute_relative_error_percent"] for row in camera_rows) * 1.06)
    save(fig, out / "cameras/focal_error_by_frame", "Focal-length discrepancy along the training sequence",
         "Per camera: 50 x (|fx_pred / fx_ref - 1| + |fy_pred / fy_ref - 1|), using image-size-normalized focal lengths.")

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.0), sharex="col", sharey="row")
    for col, (scene, label, *_) in enumerate(SCENES):
        for method in METHODS:
            data = sorted([row for row in camera_rows if row["scene"] == scene and row["method"] == method], key=lambda row: row["frame_id"])
            for i, key in enumerate(("translation_error_over_reference_radius_percent", "rotation_error_deg")):
                axes[i, col].plot([row["frame_id"] for row in data], [row[key] for row in data], color=COLORS[method], lw=1.25)
        axes[0, col].set_title(label)
        axes[1, col].set_xlabel("Original frame ID")
        for ax in axes[:, col]:
            ax.set_ylim(bottom=0)
            ax.grid()
    axes[0, 0].set_ylabel("Center error (% of reference radius)")
    axes[1, 0].set_ylabel("Rotation error (degrees)")
    axes[0, 0].set_ylim(0, max(row["translation_error_over_reference_radius_percent"] for row in camera_rows) * 1.06)
    axes[1, 0].set_ylim(0, max(row["rotation_error_deg"] for row in camera_rows) * 1.06)
    save(fig, out / "cameras/pose_error_by_frame", "Camera-pose discrepancy along the training sequence",
         "Training cameras after each method's single global alignment; supplied reference units are not assumed to be meters.")

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5), sharey=True)
    for ax, (scene, label, *_) in zip(axes, SCENES):
        for method in METHODS:
            data = [row for row in training_rows if row["scene"] == scene and row["method"] == method]
            initial = next(row["initial_points"] for row in rows if row["scene"] == scene and row["method"] == method)
            ax.plot([0] + [row["iteration"] / 1000 for row in data], [initial / 1e6] + [row["gaussian_count"] / 1e6 for row in data], color=COLORS[method], lw=1.8)
        ax.set(title=label, xlabel="Training iterations (thousands)", xlim=(0, 30), ylim=(0, None))
        ax.grid()
    axes[0].set_ylabel("Gaussian count (millions)")
    axes[0].set_ylim(0, max(row["gaussian_count"] for row in training_rows) / 1e6 * 1.06)
    save(fig, out / "curves/gaussian_count", "Gaussian population during densification and pruning",
         "Measured every 100 iterations, plus the initial point count at step zero. Method-native initial point counts are retained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--from-data", type=Path, help="Rebuild using only a previously published publication_data.json")
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "part1/results").resolve()
    bundle = read_json(args.from_data) if args.from_data else collect(root)
    rows, cameras, validation, training, tests = derive(bundle)
    write_json(out / "metrics/publication_data.json", bundle, compact=True)
    write_json(out / "metrics/summary.json", {"schema_version": 1, "definitions": bundle["definitions"], "scenes": bundle["scenes"], "runs": rows})
    write_csv(out / "metrics/summary.csv", rows)
    write_csv(out / "metrics/test_per_view.csv", tests)
    camera_keys = ["scene", "method", "registered_train_cameras", "ate_rmse_reference_units", "nate_percent", "rotation_mean_deg", "rotation_median_deg",
                   "focal_mean_absolute_relative_error_percent", "fx_mean_absolute_relative_error_percent", "fy_mean_absolute_relative_error_percent",
                   "fx_mean_signed_relative_error_percent", "fy_mean_signed_relative_error_percent"]
    write_csv(out / "cameras/summary.csv", [{key: row[key] for key in camera_keys} for row in rows])
    write_csv(out / "cameras/per_camera.csv", cameras)
    write_csv(out / "curves/validation.csv", validation)
    write_csv(out / "curves/training.csv", training)
    plot_all(out, rows, cameras, validation, training)
    write_json(out / "metrics/verification.json", {"runs": len(rows), "camera_observations": len(cameras),
        "test_view_observations": len(tests), "validation_snapshots": len(validation), "training_samples": len(training),
        "checks": ["Nine complete final runs only", "Test means recomputed from per-view observations",
                   "Validation means recomputed from per-view observations", "Pose errors recomputed from camera matrices and saved alignment",
                   "Focal errors computed from per-axis absolute relative errors", "Recomputed metrics match recorded final summaries",
                   "All 30k Gaussian counts match training logs"],
        "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__}})
    print(json.dumps({"out": str(out), "runs": len(rows), "figures": 8,
                      "publication_data_bytes": (out / "metrics/publication_data.json").stat().st_size}))


if __name__ == "__main__":
    main()
