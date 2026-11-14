#!/usr/bin/env python3
"""Render held-out views at fixed reference cameras and calculate Part 1 metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from p1_train_support import (build_camera, file_hash, initialization_context, offline_lpips_vgg, project_path, read_protocol,
                              reference_camera_in_prediction, require_single_gpu_environment, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("external/gaussian-splatting"))
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--cpu-threads", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    require_single_gpu_environment()
    args.manifest = project_path(args.manifest, "manifest")
    args.initialization = project_path(args.initialization, "initialization")
    args.repo = project_path(args.repo, "3DGS source")
    args.model = project_path(args.model, "trained model")
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from PIL import Image, ImageDraw
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    from utils.loss_utils import ssim
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_threads)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    manifest, predicted, train_frames, alignment, registration = read_protocol(args.manifest, args.initialization)
    protocol_path = project_path(args.model / "training_protocol.json", "training protocol")
    training_protocol = json.loads(protocol_path.read_text())
    if training_protocol["manifest_sha256"] != file_hash(args.manifest):
        raise ValueError("Manifest changed after training")
    if training_protocol["cameras_sha256"] != file_hash(args.initialization / "cameras.json"):
        raise ValueError("Initialization changed after training")
    context = initialization_context(args.initialization, args.manifest)
    if context != training_protocol.get("initialization_context"):
        raise ValueError("Initialization context changed after training")
    model = GaussianModel(3, "default")
    point_cloud_path = project_path(args.model / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply", "trained point cloud")
    model.load_ply(str(point_cloud_path), False)
    metadata_path = args.model / "point_cloud" / f"iteration_{args.iteration}" / "metadata.json"
    if metadata_path.exists():
        metadata_path = project_path(metadata_path, "trained point metadata")
        model.active_sh_degree = json.loads(metadata_path.read_text())["active_sh_degree"]
    pipeline_parser = argparse.ArgumentParser()
    pipeline = PipelineParams(pipeline_parser).extract(pipeline_parser.parse_args([]))
    for key, value in training_protocol["pipeline"].items():
        setattr(pipeline, key, value)
    lpips_model = offline_lpips_vgg()
    background = torch.zeros(3, device="cuda")
    output = args.model / "evaluation" / f"{args.split}_{args.iteration}"
    output.mkdir(parents=True, exist_ok=True)
    frames = [f for f in manifest["frames"] if f["split"] == args.split]
    if not frames:
        raise ValueError("Requested evaluation split is empty")
    selected = set(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int).tolist())
    preview_rows = []
    records = []
    with torch.no_grad():
        for index, frame in enumerate(frames):
            camera = build_camera(frame, frame.get("K_ref", frame["K"]),
                reference_camera_in_prediction(frame.get("c2w_ref", frame["c2w"]), alignment), index)
            prediction = render(camera, model, pipeline, background, use_trained_exp=False, separate_sh=False)["render"].clamp(0, 1)
            target = camera.original_image.cuda().clamp(0, 1)
            mse = torch.mean((prediction - target) ** 2)
            record = {"name": frame["name"], "psnr": float((-10 * torch.log10(mse.clamp_min(1e-12))).item()),
                      "ssim": float(ssim(prediction, target).item()),
                      "lpips_vgg": float(lpips_model(prediction[None], target[None], normalize=True).item())}
            records.append(record)
            image_array = (prediction.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            rendered = Image.fromarray(image_array)
            rendered.save(output / (Path(frame["name"]).stem + "_render.png"))
            if index in selected:
                target_array = (target.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                absolute_error = np.abs(image_array.astype(np.float32) - target_array.astype(np.float32)).mean(-1)
                error_array = np.stack([np.minimum(absolute_error * 4, 255), np.zeros_like(absolute_error), np.zeros_like(absolute_error)], axis=-1).astype(np.uint8)
                width = min(640, frame["width"])
                height = round(frame["height"] * width / frame["width"])
                row = Image.new("RGB", (width * 3, height + 28), "white")
                for column, picture in enumerate((Image.fromarray(target_array), rendered, Image.fromarray(error_array))):
                    row.paste(picture.resize((width, height), Image.Resampling.LANCZOS), (column * width, 28))
                draw = ImageDraw.Draw(row)
                draw.text((4, 6), f"{frame['name']}  Reference", fill="black")
                draw.text((width + 4, 6), f"Render  PSNR {record['psnr']:.2f}", fill="black")
                draw.text((2 * width + 4, 6), "Absolute RGB error x4", fill="black")
                preview_rows.append(row)
            print("PART1_TEST_VIEW " + json.dumps(record), flush=True)
            del prediction, target, camera
    grid = Image.new("RGB", (max(row.width for row in preview_rows), sum(row.height for row in preview_rows)), "white")
    offset = 0
    for row in preview_rows:
        grid.paste(row, (0, offset))
        offset += row.height
    grid.save(output / "comparison.png")
    torch.cuda.synchronize()
    metrics = {"scene": manifest.get("scene"), "method": json.loads((args.initialization / "cameras.json").read_text()).get("method"),
               "split": args.split, "iteration": args.iteration, "view_count": len(records),
               "psnr": float(np.mean([r["psnr"] for r in records])), "ssim": float(np.mean([r["ssim"] for r in records])),
               "lpips_vgg": float(np.mean([r["lpips_vgg"] for r in records])), "per_view": records,
               "registration": registration, "pose_alignment": alignment, "evaluation_seconds": time.perf_counter() - started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "protocol": "Full native-resolution RGB; fixed reference K and poses transformed by one train-fitted Sim3; no test pose/exposure optimization.",
               "gaussian_count": len(model.get_xyz)}
    if context is not None:
        metrics["initialization_context"] = context
        metrics["protocol"] += " Reference-K-assisted initialization with re-backprojected predicted depth before training; predicted poses retained and normal train-only alignment."
    write_json(output / "metrics.json", metrics)
    print("PART1_METRICS " + json.dumps({k: v for k, v in metrics.items() if k not in ("per_view", "pose_alignment")}), flush=True)


if __name__ == "__main__":
    main()
