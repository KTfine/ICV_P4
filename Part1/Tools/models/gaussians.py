#!/usr/bin/env python3
"""Train an explicitly split Part 1 scene with upstream 3DGS optimization.

Must be launched by the guarded Scripts/run.sh part1 coordinator. Held-out RGB is decoded for content
integrity checks only; test RGB never enters optimization or validation scoring.
"""
from __future__ import annotations

import argparse
import json
import os
from Part1.Tools.configs.paths import PART1_RUNTIME
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from Part1.Tools.models.support import (
    file_hash,
    make_scene_class,
    project_path,
    require_single_gpu_environment,
    write_json,
)


from Part1.Tools.configs.settings import (
    TRAINING_ITERATIONS, COMPARISON_ITERATION, VALIDATION_ITERATIONS, TRAINING,
)


def validate_training(model, optimizer):
    """Reject changed upstream defaults before training the frozen paper recipe."""
    for key, expected in TRAINING.items():
        if getattr(optimizer, key) != expected:
            raise ValueError(f"Frozen optimizer setting changed: {key}")
    for key, expected in {"sh_degree": 3, "resolution": 1, "depths": "", "train_test_exp": False}.items():
        if getattr(model, key) != expected:
            raise ValueError(f"Frozen model setting changed: {key}")
    return {**TRAINING, "seed": 42, "sh_degree": 3, "comparison_iteration": COMPARISON_ITERATION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=PART1_RUNTIME/'external/gaussian-splatting')
    parser.add_argument("--iterations", type=int, default=TRAINING_ITERATIONS)
    parser.add_argument("--stop-after",type=int,choices=(COMPARISON_ITERATION,TRAINING_ITERATIONS),default=TRAINING_ITERATIONS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    require_single_gpu_environment()
    args.manifest = project_path(args.manifest, "manifest")
    args.initialization = project_path(args.initialization, "initialization")
    args.repo = project_path(args.repo, "3DGS source")
    from Part1.Tools.configs.paths import require_model_directory
    args.output = project_path(require_model_directory(args.output), "training output", must_exist=False)
    project_path(args.initialization / "cameras.json", "initialized cameras")
    project_path(args.initialization / "points.ply", "initial points")
    if args.iterations != TRAINING_ITERATIONS or args.seed != 42:
        parser.error("The paper uses a 15k trajectory, a 3k comparison state and seed 42")
    if (args.output / "training_status.json").exists():
        raise RuntimeError("Training output already exists; use a fresh run directory")
    sys.path.insert(0, str(args.repo.resolve()))
    from arguments import ModelParams, OptimizationParams, PipelineParams
    defaults = argparse.ArgumentParser()
    model_group, optimizer_group, pipe_group = ModelParams(defaults), OptimizationParams(defaults), PipelineParams(defaults)
    options = defaults.parse_args([])
    options.source_path = str(args.initialization.resolve())
    options.model_path = str(args.output.resolve())
    options.resolution = 1
    options.data_device = "cpu"
    options.eval = True
    options.train_test_exp = False
    options.depths = ""
    options.sh_degree = 3
    options.iterations = args.iterations
    options.depth_l1_weight_init = options.depth_l1_weight_final = 0.0
    options.exposure_lr_init = options.exposure_lr_final = 0.0
    model, optimizer, pipe = model_group.extract(options), optimizer_group.extract(options), pipe_group.extract(options)
    manifest=json.loads(args.manifest.read_text())
    has_validation=any(f['split']=='val' for f in manifest['frames'])
    checkpoints = [i for i in VALIDATION_ITERATIONS if i<=args.stop_after] if has_validation else []
    saved_iterations = sorted({COMPARISON_ITERATION,args.stop_after})
    resolved_training = validate_training(model, optimizer)
    # Validate the actual upstream defaults before importing its CUDA backend or
    # creating outputs. Device initialization remains inside the external guard.
    import torch
    import train as upstream
    from utils.loss_utils import ssim
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = False
    upstream.Scene = make_scene_class(args.manifest, args.initialization)
    upstream.network_gui.try_connect = lambda: None
    # Use the same public SSIM implementation for loss in every run.
    upstream.FUSED_SSIM_AVAILABLE = False
    started = time.perf_counter()
    validation_seconds = 0.0
    training_gpu_seconds = 0.0
    latest_iteration = 0
    saving_seconds = 0.0
    protocol = {
        "manifest": str(args.manifest.resolve()), "manifest_sha256": file_hash(args.manifest),
        "initialization": str(args.initialization.resolve()),
        "cameras_sha256": file_hash(args.initialization / "cameras.json"),
        "points_sha256": file_hash(args.initialization / "points.ply"),
        "upstream_repo": str(args.repo.resolve()), "seed": args.seed,
        "resolved_training_configuration": resolved_training,
        "optimization": vars(optimizer), "pipeline": vars(pipe), "model": vars(model),
        "validation_iterations": checkpoints, "test_rgb_used_for_training": False,
        "stop_after":args.stop_after,
        "stopping_rule":"Stop immediately after saving the comparison state; optimizer schedules remain those of the frozen 15k trajectory.",
        "exposure_optimization": False, "camera_optimization": False,
        "reference_pose_usage": "global alignment on training cameras for evaluation only",
        "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "gpu_name": torch.cuda.get_device_name(0),
        "python_version": sys.version.split()[0], "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "projection": "full pinhole K with integer pixel-center convention", "saved_iterations": saved_iterations,
        "gpu_timing_scope": "Upstream CUDA events cover learning-rate update/render/loss/backward, excluding optimizer and densification; wall timings cover the complete process.",
    }
    protocol["cpu_threads"] = args.cpu_threads
    write_json(args.output / "training_protocol.json", protocol)
    original_save = upstream.Scene.save

    class ComparisonCheckpointSaved(Exception):
        """Stop only after the unmodified upstream comparison state was exported."""

    def save(scene, iteration):
        nonlocal saving_seconds
        torch.cuda.synchronize()
        begin = time.perf_counter()
        original_save(scene, iteration)
        torch.cuda.synchronize()
        duration = time.perf_counter() - begin
        saving_seconds += duration
        write_json(args.output / "point_cloud" / f"iteration_{iteration}" / "timing.json", {
            "save_seconds": duration, "cumulative_save_seconds": saving_seconds,
            "training_seconds": begin - started - validation_seconds - (saving_seconds - duration),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "scope": "Wall time through the saved state, excluding validation and previous checkpoint saves; includes scene setup and training logging.",
        })
        if iteration==args.stop_after and args.stop_after<args.iterations:
            raise ComparisonCheckpointSaved

    upstream.Scene.save = save

    def report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene, render_func, render_args, train_test_exp):
        nonlocal validation_seconds, training_gpu_seconds, latest_iteration
        latest_iteration = iteration
        training_gpu_seconds += float(elapsed) / 1000.0
        if iteration % 100 == 0 or iteration in checkpoints:
            record = {"iteration": iteration, "loss": float(loss.item()), "l1": float(Ll1.item()),
                      "wall_seconds": time.perf_counter() - started, "training_gpu_seconds": training_gpu_seconds,
                      "gaussian_count": len(scene.gaussians.get_xyz)}
            with (args.output / "training_curve.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        if iteration not in checkpoints:
            return
        torch.cuda.synchronize()
        val_start = time.perf_counter()
        rows = []
        for camera in scene.getTestCameras():
            predicted = render_func(camera, scene.gaussians, *render_args)["render"].clamp(0, 1)
            target = camera.original_image.to(predicted.device).clamp(0, 1)
            mse = torch.mean((predicted - target) ** 2)
            rows.append({"name": camera.image_name, "psnr": float((-10 * torch.log10(mse.clamp_min(1e-12))).item()),
                         "ssim": float(ssim(predicted, target).item())})
            del predicted, target
        torch.cuda.synchronize()
        duration = time.perf_counter() - val_start
        validation_seconds += duration
        result = {"iteration": iteration, "split": "val", "views": rows,
                  "gaussian_count": int(len(scene.gaussians.get_xyz)),
                  "psnr": float(np.mean([r["psnr"] for r in rows])) if rows else None,
                  "ssim": float(np.mean([r["ssim"] for r in rows])) if rows else None,
                  "wall_seconds": time.perf_counter() - started,
                  "wall_excluding_validation_seconds": time.perf_counter() - started - validation_seconds - saving_seconds,
                  "training_gpu_seconds": training_gpu_seconds, "validation_seconds": duration,
                  "gaussian_count": len(scene.gaussians.get_xyz)}
        write_json(args.output / "validation" / f"iteration_{iteration}.json", result)
        print("PART1_VALIDATION " + json.dumps({k: v for k, v in result.items() if k != "views"}), flush=True)
        write_json(args.output / "training_status.json", {"status": "running", "iteration": iteration, "wall_seconds": time.perf_counter() - started})

    upstream.training_report = report
    write_json(args.output / "training_status.json", {"status": "running", "iteration": 0, "pid": os.getpid(), "started_unix": time.time()})
    try:
        try:
            upstream.training(model, optimizer, pipe, checkpoints, saved_iterations, [], None, -1)
        except ComparisonCheckpointSaved:
            pass
        torch.cuda.synchronize()
        write_json(args.output / "training_status.json", {
            "status": "complete", "iteration": args.stop_after, "wall_seconds": time.perf_counter() - started,
            "validation_seconds": validation_seconds, "saving_seconds": saving_seconds, "training_gpu_seconds": training_gpu_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "completed_unix": time.time()})
    except BaseException as error:
        write_json(args.output / "training_status.json", {"status": "failed", "iteration": latest_iteration,
            "error": repr(error), "traceback": traceback.format_exc(), "wall_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        raise


if __name__ == "__main__":
    main()
