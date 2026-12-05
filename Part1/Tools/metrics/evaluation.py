#!/usr/bin/env python3
"""Render held-out views at fixed reference cameras and calculate Part 1 metrics."""
from __future__ import annotations

import argparse
import json
from Part1.Tools.configs.paths import PART1_RUNTIME
from pathlib import Path
import sys
import time

import numpy as np

from Part1.Tools.models.support import (
    build_camera,
    file_hash,
    initialization_context,
    offline_lpips_vgg,
    project_path,
    read_protocol,
    reference_camera_in_prediction,
    require_single_gpu_environment,
    write_json,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=PART1_RUNTIME/'external/gaussian-splatting')
    parser.add_argument("--iteration", type=int, default=3000)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--cpu-threads", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--image-manifest", type=Path, help="Verified path-only relocation to the shared Data tree")
    parser.add_argument("--output", type=Path, help="Directory for numerical evaluation records")
    parser.add_argument("--renders", type=Path, help="Directory for independent native-resolution PNGs")
    parser.add_argument("--modules", type=Path, help="Isolated native modules matching the pinned rasterizer source")
    args = parser.parse_args(argv)
    require_single_gpu_environment()
    args.manifest = project_path(args.manifest, "manifest")
    args.initialization = project_path(args.initialization, "initialization")
    args.repo = project_path(args.repo, "3DGS source")
    args.model = project_path(args.model, "trained model")
    if args.modules is not None:
        sys.path.insert(0, str(project_path(args.modules, "native modules")))
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from PIL import Image
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    from utils.loss_utils import ssim
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_threads)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    manifest, predicted, train_frames, alignment, registration = read_protocol(
        args.manifest, args.initialization, image_manifest=args.image_manifest)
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
    retained = (args.model / 'point_cloud.ply').is_file()
    state = args.model if retained else args.model / 'point_cloud' / f'iteration_{args.iteration}'
    point_cloud_path = project_path(state / 'point_cloud.ply', "trained point cloud")
    model.load_ply(str(point_cloud_path), False)
    metadata_path = state / 'metadata.json'
    if metadata_path.exists():
        metadata_path = project_path(metadata_path, "trained point metadata")
        metadata = json.loads(metadata_path.read_text())
        if metadata['iteration'] != args.iteration:
            raise ValueError('The retained scene does not match the requested iteration.')
        model.active_sh_degree = metadata['active_sh_degree']
    pipeline_parser = argparse.ArgumentParser()
    pipeline = PipelineParams(pipeline_parser).extract(pipeline_parser.parse_args([]))
    for key, value in training_protocol["pipeline"].items():
        setattr(pipeline, key, value)
    lpips_model = offline_lpips_vgg()
    background = torch.zeros(3, device="cuda")
    from Part1.Tools.configs.paths import run_directory
    default_output = (run_directory('Part1', 'retained_evaluation') / args.model.parent.name / args.model.name
                      if retained else args.model / 'evaluation') / f'{args.split}_{args.iteration}'
    output = project_path(args.output, "evaluation output", must_exist=False) if args.output else default_output
    output.mkdir(parents=True, exist_ok=True)
    renders = project_path(args.renders, "render output", must_exist=False) if args.renders else output
    renders.mkdir(parents=True, exist_ok=True)
    frames = [f for f in manifest["frames"] if f["split"] == args.split]
    if not frames:
        raise ValueError("Requested evaluation split is empty")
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
            rendered.save(renders / (Path(frame["name"]).stem + "_render.png"))
            print("PART1_TEST_VIEW " + json.dumps(record), flush=True)
            del prediction, target, camera
    torch.cuda.synchronize()
    metrics = {"scene": manifest.get("scene"), "method": json.loads((args.initialization / "cameras.json").read_text()).get("method"),
               "split": args.split, "iteration": args.iteration, "view_count": len(records),
               "psnr": float(np.mean([r["psnr"] for r in records])), "ssim": float(np.mean([r["ssim"] for r in records])),
               "lpips_vgg": float(np.mean([r["lpips_vgg"] for r in records])), "per_view": records,
               "registration": registration, "pose_alignment": alignment, "evaluation_seconds": time.perf_counter() - started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "protocol": "Full native-resolution RGB; fixed reference K and poses transformed by one train-fitted Sim3; no test pose/exposure optimization.",
               "gaussian_count": len(model.get_xyz),
               "evaluation_gpu_name": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
               "cuda_version": torch.version.cuda,
               "manifest_sha256": file_hash(args.manifest),
               "canonical_manifest_sha256": file_hash(args.image_manifest) if args.image_manifest else None,
               "cameras_sha256": file_hash(args.initialization / "cameras.json"),
               "checkpoint_sha256": file_hash(point_cloud_path),
               "training_protocol_sha256": file_hash(protocol_path),
               "render_directory": str(renders)}
    write_json(output / "metrics.json", metrics)
    print("PART1_METRICS " + json.dumps({k: v for k, v in metrics.items() if k not in ("per_view", "pose_alignment")}), flush=True)


if __name__ == "__main__":
    main()
