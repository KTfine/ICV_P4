"""Presentation only: draw stored renders and verified metrics without training."""
from __future__ import annotations

from pathlib import Path
from dataset import PART2, SCENES
from storage import pillow

def comparison_image(full_images, sparse_images, references, rows):
    Image, ImageDraw, ImageFont, ImageOps, _ = pillow()
    width, height, gap, left, top = 480, 300, 16, 112, 76
    canvas = Image.new("RGB", (left + 3 * (width + gap), top + 3 * (height + gap)), "#f4f6f8")
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=18)
    phase = rows[next(iter(SCENES))]["evaluation_split"]
    draw.text((left / 2, 35), phase.title(), fill="#15202b", font=font, anchor="mm")
    for column, dataset in enumerate(SCENES):
        x = left + column * (width + gap)
        draw.text((x + width / 2, 22), dataset, fill="#15202b", font=font, anchor="mm")
        draw.text((x + width / 2, 48), rows[dataset]["preview_image_id"], fill="#485460", font=font, anchor="mm")
        for row_index, collection in enumerate((references, full_images, sparse_images)):
            y = top + row_index * (height + gap)
            draw.rectangle((x, y, x + width - 1, y + height - 1), fill="#17202a")
            fitted = ImageOps.contain(collection[dataset], (width, height), Image.Resampling.LANCZOS)
            canvas.paste(fitted, (x + (width - fitted.width) // 2, y + (height - fitted.height) // 2))
    for index, label in enumerate(("Original", "Full", "Sparse")):
        draw.text((left / 2, top + index * (height + gap) + height / 2), label, fill="#15202b", font=font, anchor="mm")
    return canvas

def metric_figure(rows, destination, *, reference=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    metrics = (("psnr", "PSNR (dB) ↑"), ("ssim", "SSIM ↑"), ("lpips", "LPIPS ↓"),
               ("ate_rmse", "ATE ↓ (scene units)"), ("rotation_error_deg", "Rotation error (°) ↓"),
               ("initialization_seconds", "Initialization (s) ↓"),
               ("total_seconds", "Reconstruction (s) ↓"), ("peak_vram_gb", "Peak VRAM (GiB) ↓"))
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), layout="constrained")
    fig.patch.set_facecolor("#f4f6f8")
    for ax, (metric, label) in zip(axes.flat, metrics):
        x = np.arange(len(rows))
        prefixes = ("reference", "current") if reference else ("full", "sparse")
        if metric == "ate_rmse":
            # A shared bar scale would imply comparable coordinate units.
            ax.set_axis_off()
            ax.set_title("ATE ↓ — compare within each scene only", loc="left")
            table = ax.table(
                cellText=[[row["dataset"], *[
                    "N/A" if row[f"{prefix}_{metric}"] is None else f"{row[f'{prefix}_{metric}']:.4f}"
                    for prefix in prefixes]] for row in rows],
                colLabels=["Scene-specific units", *[prefix.title() for prefix in prefixes]],
                cellLoc="center", loc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
            continue
        colors = ("#7c8795", "#317da0")
        for shift, prefix, color in zip((-.18, .18), prefixes, colors):
            values = [row[f"{prefix}_{metric}"] for row in rows]
            positions = [i for i, value in enumerate(values) if value is not None]
            ax.bar(x[positions] + shift, [values[i] for i in positions], .34,
                   label=prefix.title(), color=color)
            for i in positions:
                ax.annotate(f"{values[i]:.3f}" if metric in ("ssim", "lpips") else f"{values[i]:.2f}",
                            (x[i] + shift, values[i]), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=8)
        ax.set_xticks(x, [row["dataset"] for row in rows], fontsize=9)
        ax.set_title(label, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.22)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(destination, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_run(number, options, *, model_dir=PART2, destination=None):
    from evaluation import compare_round, compare_runs
    from storage import write_csv
    rows, images, _ = compare_round(model_dir, number)
    destination = Path(destination) if destination else Path(model_dir) / "output" / str(number)
    destination.mkdir(parents=True, exist_ok=True)
    if not options["enabled"]:
        return
    if options["image_comparison"]:
        comparison_image(*images).save(destination / "comparison.png")
    if options["metric_comparison"]:
        metric_figure(rows, destination / "metrics.png")
    previous = options.get("compare_with_run")
    if previous is not None:
        compared = compare_runs(model_dir, number, previous)
        for setting in ("full", "sparse"):
            subset = [row for row in compared if row["setting"] == setting]
            stem = f"vs_{previous}_{setting}"
            write_csv(destination / f"{stem}.csv", list(subset[0]), subset, replace=True)
            if options["metric_comparison"]:
                metric_figure(subset, destination / f"{stem}.png", reference=True)
    print(f"Saved figures for run {number}: {destination}")
