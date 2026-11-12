#!/usr/bin/env python3
"""Make reproducible Part 1 render plates from native reference/render PNGs.

No inference or image enhancement is performed. Figures use first/middle/last
ordered test views and a fixed central ROI. Numerical PSNR labels come from the
original float-render evaluation; illustrative errors use saved 8-bit PNGs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "4"

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

SCENES = (
    ("part1-re10k-v2", "re10k-1", "Re10k-1"),
    ("part1-waymo-v3", "waymo-405841", "Waymo-405841"),
    ("part1-dl3dv-v2", "dl3dv-2", "DL3DV-2"),
)
METHODS = ("colmap", "vggt", "omega")
LABELS = ("Reference", "COLMAP", "VGGT", "VGGT-Omega")
COLORS = ("#334155", "#2563eb", "#e67700", "#059669")
INK, MUTED, BG = "#182238", "#536176", "#f4f6fa"
ROI = (0.25, 0.25, 0.75, 0.75)
ERROR_MAX = 0.25


def font(size: int, bold: bool = False):
    names = (["DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"] if bold
             else ["DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def write(draw, pos, text, size=24, fill=INK, bold=False):
    draw.text(pos, text, fill=fill, font=font(size, bold))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_reference(root, assets, protocol, scene, name, manifest):
    frame = next(f for f in manifest["frames"] if f["name"] == name)
    candidates = [assets / scene / "test" / "reference" / name,
                  assets / scene / "reference" / name,
                  root / "data" / protocol / scene / "images" / name]
    # Use only the explicit current-project image path, never historical sources.
    for key in ("image_path", "path"):
        if key in frame:
            value = Path(frame[key])
            if not value.is_absolute():
                candidates.append(root / value)
            elif value.is_relative_to(root):
                candidates.append(value)
    for path in candidates:
        if path.is_file():
            image = Image.open(path).convert("RGB")
            if image.size != (frame["width"], frame["height"]):
                raise ValueError(f"Reference is not native resolution: {path}")
            return image, path
    raise FileNotFoundError(f"Native reference missing: {scene}/{name}; checked {candidates}")


def find_render(root, assets, protocol, scene, method, name, size):
    filename = Path(name).stem + "_render.png"
    candidates = [assets / scene / "test" / method / filename,
                  assets / scene / method / filename,
                  root / "outputs" / protocol / scene / method / "evaluation" / "test_30000" / filename]
    for path in candidates:
        if path.is_file():
            image = Image.open(path).convert("RGB")
            if image.size != size:
                raise ValueError(f"Reference/render size mismatch: {path}")
            return image, path
    raise FileNotFoundError(f"Native render missing: {scene}/{method}/{filename}")


def panel(image, size, *, nearest=False):
    # Enlargement of low-resolution scenes is a display operation only.
    filt = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return image.resize(size, filt)


def montage(scene_label, records, out):
    pw = 480
    ph = round(records[0]["images"][0].height * pw / records[0]["images"][0].width)
    gap, margin, head, band, footer = 18, 28, 132, 55, 70
    width = 2 * margin + 4 * pw + 3 * gap
    height = head + len(records) * (band + ph + gap) + footer
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    write(draw, (margin, 20), f"{scene_label}  |  Final held-out views", 34, bold=True)
    write(draw, (margin, 65), "30,000 iterations  /  same reference cameras  /  first, middle and last ordered test views", 22, MUTED)
    for col, label in enumerate(LABELS):
        x = margin + col * (pw + gap)
        write(draw, (x, 101), label, 25, COLORS[col], True)
    for row, record in enumerate(records):
        y = head + row * (band + ph + gap)
        for col, img in enumerate(record["images"]):
            x = margin + col * (pw + gap)
            text = record["name"] if col == 0 else f"PSNR {record['psnr'][col-1]:.2f} dB"
            write(draw, (x, y + 12), text, 23, MUTED)
            image.paste(panel(img, (pw, ph)), (x, y + band))
    write(draw, (margin, height - 54), "Views are selected by frame order, not by method performance. Display resizing does not change reported metrics.", 21, MUTED)
    image.save(out, optimize=True)


def detail(scene_label, record, out):
    pw = 480
    w, h = record["images"][0].size
    ph = round(h * pw / w)
    box = tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(ROI))
    gap, margin, head, band, footer = 18, 28, 132, 44, 83
    width = 2 * margin + 4 * pw + 3 * gap
    height = head + 3 * (band + ph + gap) + footer
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    write(draw, (margin, 20), f"{scene_label}  |  Detail and image residual", 34, bold=True)
    write(draw, (margin, 65), f"Middle test view: {record['name']}  /  fixed central 50% crop  /  identical crop and error scale for all methods", 22, MUTED)
    for col, label in enumerate(LABELS):
        x = margin + col * (pw + gap)
        write(draw, (x, 101), label, 25, COLORS[col], True)
        for row in range(2):
            y = head + row * (band + ph + gap)
            write(draw, (x, y + 8), "Full view" if row == 0 else "Central crop (enlarged)", 22, MUTED)
            img = record["images"][col]
            if row == 0:
                tile = panel(img, (pw, ph))
                td = ImageDraw.Draw(tile)
                scaled_box = tuple(round(v * (pw if i % 2 == 0 else ph)) for i, v in enumerate(ROI))
                td.rectangle(scaled_box, outline="#fde047", width=3)
            else:
                tile = panel(img.crop(box), (pw, ph), nearest=True)
            image.paste(tile, (x, y + band))
    y = head + 2 * (band + ph + gap)
    write(draw, (margin, y + 8), "How to read the residual", 22, MUTED)
    write(draw, (margin, y + band + 14), "RGB mean absolute error", 23, bold=True)
    write(draw, (margin, y + band + 53), "on the same central crop", 22, MUTED)
    gradient = np.linspace(0, 1, pw - 40)[None, :]
    bar = Image.fromarray((colormaps["inferno"](gradient)[..., :3] * 255).astype(np.uint8)).resize((pw - 40, 30))
    image.paste(bar, (margin, y + band + 102))
    write(draw, (margin, y + band + 140), "0", 21, MUTED)
    write(draw, (margin + pw - 110, y + band + 140), ">= 0.25", 21, MUTED)
    write(draw, (margin, y + band + 184), "Darker = closer to reference", 22, MUTED)
    target = np.asarray(record["images"][0], dtype=np.float32) / 255
    for col in range(1, 4):
        x = margin + col * (pw + gap)
        write(draw, (x, y + 8), "Absolute RGB error", 22, MUTED)
        pred = np.asarray(record["images"][col], dtype=np.float32) / 255
        residual = np.abs(pred - target).mean(axis=-1)
        heat = Image.fromarray((colormaps["inferno"](np.clip(residual / ERROR_MAX, 0, 1))[..., :3] * 255).round().astype(np.uint8))
        image.paste(panel(heat.crop(box), (pw, ph), nearest=True), (x, y + band))
    write(draw, (margin, height - 65), "Errors are illustrative, computed from native 8-bit reference/render PNGs; colors saturate at MAE 0.25 (RGB in [0,1]).", 21, MUTED)
    write(draw, (margin, height - 35), "The crop is fixed geometrically, not selected from the error map. No image enhancement or per-method color adjustment.", 21, MUTED)
    image.save(out, optimize=True)
    return box


def stages(scene, label, assets, out):
    selection = read_json(assets / scene / "selection.json")
    name = selection["validation_names"][1]
    reference = Image.open(assets / scene / "stages" / "reference" / name).convert("RGB")
    pw = 480
    ph = round(reference.height * pw / reference.width)
    gap, margin, head, band, footer = 18, 28, 132, 44, 75
    width = 2 * margin + 4 * pw + 3 * gap
    height = head + 3 * (band + ph + gap) + footer
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    write(draw, (margin, 20), f"{label}  |  How reconstruction changes during training", 34, bold=True)
    write(draw, (margin, 65), f"Fixed middle validation view: {name}  /  saved checkpoints  /  no retraining or view optimization", 22, MUTED)
    columns = ("Reference", "1,000 iterations", "7,000 iterations", "30,000 iterations")
    for col, title in enumerate(columns):
        write(draw, (margin + col * (pw + gap), 101), title, 25, INK, True)
    for row, method in enumerate(METHODS):
        y = head + row * (band + ph + gap)
        write(draw, (margin, y + 8), LABELS[row + 1], 23, COLORS[row + 1], True)
        images = [reference] + [Image.open(assets / scene / "stages" / method / str(step) / name).convert("RGB")
                                for step in (1000, 7000, 30000)]
        for col, img in enumerate(images):
            if img.size != reference.size:
                raise ValueError(f"Stage image size mismatch: {scene}/{method}/{name}")
            image.paste(panel(img, (pw, ph)), (margin + col * (pw + gap), y + band))
    write(draw, (margin, height - 57), "All panels use the same reference intrinsics and pose after the method's original train-fitted similarity alignment.", 21, MUTED)
    write(draw, (margin, height - 29), "The 30k checkpoint remains the fixed final result; these validation views illustrate the training process.", 21, MUTED)
    image.save(out, optimize=True)
    return name


def clouds(scene, label, assets, manifest, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    selection = read_json(assets / scene / "selection.json")
    camera_poses = np.asarray([f.get("c2w_ref", f["c2w"]) for f in manifest["frames"] if f["split"] == "train"])
    origin = camera_poses[:, :3, 3].mean(axis=0)
    # A shared rigid rotation for readability, derived only from reference cameras.
    u, _, vt = np.linalg.svd(camera_poses[:, :3, :3].mean(axis=0))
    mean_rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    basis = np.stack([mean_rotation[:, 0], mean_rotation[:, 2], -mean_rotation[:, 1]], axis=1)
    cloud_data = []
    for method in METHODS:
        cloud = np.load(assets / scene / f"{method}_initial_cloud.npz")
        xyz = (cloud["xyz"] - origin) @ basis
        cloud_data.append((xyz, cloud["rgb"] / 255))
    cameras = (camera_poses[:, :3, 3] - origin) @ basis
    lower = np.minimum(np.min([np.quantile(xyz, .02, axis=0) for xyz, _ in cloud_data], axis=0), cameras.min(axis=0))
    upper = np.maximum(np.max([np.quantile(xyz, .98, axis=0) for xyz, _ in cloud_data], axis=0), cameras.max(axis=0))
    pad = (upper - lower) * .03
    lower, upper = lower - pad, upper + pad
    fig = plt.figure(figsize=(15.5, 6.3), facecolor=BG)
    fig.suptitle(f"{label} | Initial point clouds in a shared reference frame", x=.04, ha="left", y=.98, fontsize=18, weight="bold", color=INK)
    fig.text(.04, .91, "Same axes, view and marker size; black line = reference training-camera trajectory", fontsize=12, color=MUTED)
    visible = {}
    for index, (method, (xyz, rgb)) in enumerate(zip(METHODS, cloud_data)):
        ax = fig.add_subplot(1, 3, index + 1, projection="3d", facecolor=BG)
        keep = ((xyz >= lower) & (xyz <= upper)).all(axis=1)
        visible[method] = int(keep.sum())
        ax.scatter(*xyz[keep].T, c=rgb[keep], s=.65, depthshade=False, linewidths=0, rasterized=True)
        ax.plot(*cameras.T, color="#0f172a", lw=1.0)
        ax.scatter(*cameras[0], color="#0f172a", s=14)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
        ax.set_box_aspect(upper - lower)
        ax.set_proj_type("ortho")
        ax.view_init(elev=22, azim=-60)
        ax.set_xlabel("Right", fontsize=9, labelpad=3)
        ax.set_ylabel("Forward", fontsize=9, labelpad=3)
        ax.set_zlabel("Up", fontsize=9, labelpad=3)
        ax.tick_params(labelsize=8, pad=0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
            axis.pane.fill = False
            axis._axinfo["grid"]["color"] = (.75, .78, .82, .35)
        info = selection["geometry"][method]
        ax.set_title(f"{LABELS[index+1]}\n{info['original_count']:,} initial points; {info['display_count']:,} sampled", fontsize=12, color=COLORS[index + 1], pad=8)
    fig.subplots_adjust(left=.02, right=.98, top=.8, bottom=.19, wspace=.03)
    fig.text(.04, .12, "Display only: seed 42, at most 30k points/method. Shared bounds cover the union of each method's 2-98% coordinate ranges.", fontsize=10, color=MUTED)
    fig.text(.04, .075, "Points outside the shared box are omitted. Units are reference coordinates, not certified meters; point density is not a quality score.", fontsize=10, color=MUTED)
    fig.savefig(out, dpi=160, facecolor=BG)
    plt.close(fig)
    return {"basis_columns_in_reference_frame": basis.tolist(), "origin_in_reference_frame": origin.tolist(),
            "shared_bounds_min": lower.tolist(), "shared_bounds_max": upper.tolist(), "visible_points": visible,
            "method_source": selection["geometry"], "orthographic_view": {"elevation_deg": 22, "azimuth_deg": -60}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("part1/results/figures"))
    parser.add_argument("--assets", type=Path, default=Path("tmp/publication-assets"))
    args = parser.parse_args()
    root, out, assets = args.root.resolve(), args.out.resolve(), args.assets.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selections = []
    for protocol, scene, label in SCENES:
        manifest = read_json(root / "data" / protocol / scene / "scene.json")
        metrics = [read_json(root / "outputs" / protocol / scene / m / "evaluation" / "test_30000" / "metrics.json") for m in METHODS]
        names = [[v["name"] for v in m["per_view"]] for m in metrics]
        if not names[0] == names[1] == names[2]:
            raise ValueError(f"Different test frame lists: {scene}")
        indices = np.linspace(0, len(names[0]) - 1, 3, dtype=int).tolist()
        records, provenance = [], []
        for idx in indices:
            name = names[0][idx]
            reference, reference_path = find_reference(root, assets, protocol, scene, name, manifest)
            renders = [find_render(root, assets, protocol, scene, m, name, reference.size) for m in METHODS]
            records.append({"name": name, "images": [reference] + [r[0] for r in renders],
                            "psnr": [m["per_view"][idx]["psnr"] for m in metrics]})
            provenance.append({"name": name, "ordered_test_index": idx, "native_size": list(reference.size)})
        montage(label, records, out / f"visual_{scene}_comparison.png")
        box = detail(label, records[1], out / f"visual_{scene}_detail.png")
        result = {"scene": scene, "views": provenance, "detail_view": records[1]["name"],
                  "detail_box_xyxy_native_pixels": list(box)}
        if (assets / scene / "stages").exists():
            result["stage_validation_view"] = stages(scene, label, assets, out / f"visual_{scene}_stages.png")
        if (assets / scene / "colmap_initial_cloud.npz").exists():
            result["initial_point_cloud"] = clouds(scene, label, assets, manifest, out / f"visual_{scene}_initial_clouds.png")
        selections.append(result)
        print(f"Created {scene}: comparison, detail and available stage/geometry plates", flush=True)
    result = {"view_selection": "np.linspace(0, test_count-1, 3, dtype=int), in stored evaluation order",
              "roi_fraction_xyxy": ROI, "error_definition": "mean(abs(render_rgb8-reference_rgb8), RGB)/255",
              "error_color_range": [0, ERROR_MAX], "error_colormap": "inferno", "error_clipped_at_max": True,
              "psnr_source": "original float-image final evaluation; not recomputed from quantized PNGs",
              "visual_only_resize": "Full panels LANCZOS; enlarged crops and residuals NEAREST; no metric changes",
              "scenes": selections}
    (out / "visual_selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
