#!/usr/bin/env python3
"""Train an explicitly split Part 1 scene with upstream 3DGS optimization.

Must be launched inside scripts/run_gpu.sh. Held-out RGB is decoded for content
integrity checks only; test RGB never enters optimization or validation scoring.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from p1_train_support import (file_hash, initialization_context, make_scene_class, project_path,
                              require_single_gpu_environment, write_json)


def validate_expected_training(expected, *, iterations, seed, model, optimizer, checkpoints):
    """Check the frozen recipe against resolved upstream defaults without CUDA.

    Defaults remain upstream-owned. A changed default must fail visibly instead
    of silently changing the experiment behind the configuration file.
    """
    training = expected.get("training")
    if not isinstance(training, dict):
        raise ValueError("Expected protocol is missing its training configuration")
    actual = {"iterations": iterations, "seed": seed, "sh_degree": model.sh_degree,
              "validation_iterations": checkpoints,
              "pose_optimization": False, "depth_supervision": False,
              "exposure_optimization": False}
    for field in ("lambda_dssim", "densify_from_iter", "densify_until_iter", "densification_interval"):
        actual[field] = getattr(optimizer, field)
    for field, value in actual.items():
        if field not in training:
            raise ValueError(f"Expected training protocol is missing {field}")
        wanted = training[field]
        equal = (math.isclose(value, wanted, rel_tol=0, abs_tol=1e-12)
                 if isinstance(value, float) and isinstance(wanted, (int, float)) and not isinstance(wanted, bool)
                 else type(value) is type(wanted) and value == wanted)
        if not equal:
            raise ValueError(f"Training configuration mismatch for {field}: resolved={value!r}, expected={wanted!r}")
    invariant_options = {
        "optimizer.iterations": (optimizer.iterations, iterations),
        "model.resolution": (model.resolution, 1),
        "model.depths": (model.depths, ""),
        "model.train_test_exp": (model.train_test_exp, False),
        "optimizer.depth_l1_weight_init": (optimizer.depth_l1_weight_init, 0.0),
        "optimizer.depth_l1_weight_final": (optimizer.depth_l1_weight_final, 0.0),
        "optimizer.exposure_lr_init": (optimizer.exposure_lr_init, 0.0),
        "optimizer.exposure_lr_final": (optimizer.exposure_lr_final, 0.0),
    }
    for field, (value, wanted) in invariant_options.items():
        if value != wanted:
            raise ValueError(f"Training configuration mismatch for {field}: {value!r} != {wanted!r}")
    return actual


def validate_baseline_recipe(context, *, model, optimizer, pipeline, seed, resolved):
    """Paired follow-ups must retain every resolved optimizer/pipeline setting."""
    from p1_train_support import PROJECT_ROOT
    baseline = project_path(PROJECT_ROOT / context["baseline_model"] / "training_protocol.json", "paired baseline protocol")
    old = json.loads(baseline.read_text())
    checks = {"optimization": (vars(optimizer), old["optimization"]),
              "pipeline": (vars(pipeline), old["pipeline"]),
              "seed": (seed, old["seed"]),
              "resolved_training_configuration": (resolved, old["resolved_training_configuration"])}
    ignored = {"source_path", "model_path"}
    checks["model"] = ({k:v for k,v in vars(model).items() if k not in ignored},
                       {k:v for k,v in old["model"].items() if k not in ignored})
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"Paired baseline full training recipe changed: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initialization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("external/gaussian-splatting"))
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-protocol", type=Path,
                        help="Frozen experiment JSON; fail if resolved training defaults disagree")
    args = parser.parse_args()
    require_single_gpu_environment()
    args.manifest = project_path(args.manifest, "manifest")
    args.initialization = project_path(args.initialization, "initialization")
    args.repo = project_path(args.repo, "3DGS source")
    args.output = project_path(args.output, "training output", must_exist=False)
    project_path(args.initialization / "cameras.json", "initialized cameras")
    project_path(args.initialization / "points.ply", "initial points")
    if args.checkpoint:
        args.checkpoint = project_path(args.checkpoint, "training checkpoint")
    expected = None
    if args.expected_protocol:
        args.expected_protocol = project_path(args.expected_protocol, "expected training protocol")
        expected = json.loads(args.expected_protocol.read_text(encoding="utf-8"))
    if args.iterations < 1:
        parser.error("iterations must be positive")
    if (args.output / "training_status.json").exists() and not args.checkpoint:
        old = json.loads((args.output / "training_status.json").read_text())
        if old.get("status") == "complete":
            raise RuntimeError("Output already completed; use a new output directory")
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
    checkpoints = sorted({value for value in (1000, 3000, 7000, 15000, 30000, args.iterations) if value <= args.iterations})
    resolved_training = (validate_expected_training(expected, iterations=args.iterations, seed=args.seed,
                         model=model, optimizer=optimizer, checkpoints=checkpoints) if expected is not None else None)
    context = initialization_context(args.initialization, args.manifest)
    if context is not None:
        if args.checkpoint:
            raise ValueError("Paired follow-ups require uninterrupted fresh training")
        validate_baseline_recipe(context, model=model, optimizer=optimizer, pipeline=pipe,
                                 seed=args.seed, resolved=resolved_training)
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
    protocol = {
        "manifest": str(args.manifest.resolve()), "manifest_sha256": file_hash(args.manifest),
        "initialization": str(args.initialization.resolve()),
        "cameras_sha256": file_hash(args.initialization / "cameras.json"),
        "points_sha256": file_hash(args.initialization / "points.ply"),
        "upstream_repo": str(args.repo.resolve()), "seed": args.seed,
        "expected_protocol": str(args.expected_protocol) if args.expected_protocol else None,
        "expected_protocol_sha256": file_hash(args.expected_protocol) if args.expected_protocol else None,
        "resolved_training_configuration": resolved_training,
        "optimization": vars(optimizer), "pipeline": vars(pipe), "model": vars(model),
        "validation_iterations": checkpoints, "test_rgb_used_for_training": False,
        "exposure_optimization": False, "camera_optimization": False,
        "reference_pose_usage": "global alignment on training cameras for evaluation only",
        "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "gpu_name": torch.cuda.get_device_name(0),
        "projection": "full pinhole K with integer pixel-center convention", "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "gpu_timing_scope": "Upstream CUDA events cover learning-rate update/render/loss/backward, excluding optimizer and densification; wall timings cover the complete process.",
        "resume_rng": "A resumed checkpoint restores optimizer/model but restarts frame sampling from the seed; it is not bitwise equivalent to an uninterrupted run.",
    }
    protocol["cpu_threads"] = args.cpu_threads
    if context is not None:
        protocol["initialization_context"] = context
        protocol["reference_pose_usage"] = "Reference training K used before step zero to backproject predicted depths; predicted training poses retained; normal train-only evaluation alignment"
        protocol["training_reference_usage"] = context["reference_usage"]
        protocol["cameras_extent_policy"] = "Normal camera extent after jointly normalizing cameras and reconstructed points"
    write_json(args.output / "training_protocol.json", protocol)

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
                  "psnr": float(np.mean([r["psnr"] for r in rows])) if rows else None,
                  "ssim": float(np.mean([r["ssim"] for r in rows])) if rows else None,
                  "wall_seconds": time.perf_counter() - started,
                  "wall_excluding_validation_seconds": time.perf_counter() - started - validation_seconds,
                  "training_gpu_seconds": training_gpu_seconds, "validation_seconds": duration,
                  "gaussian_count": len(scene.gaussians.get_xyz)}
        write_json(args.output / "validation" / f"iteration_{iteration}.json", result)
        print("PART1_VALIDATION " + json.dumps({k: v for k, v in result.items() if k != "views"}), flush=True)
        write_json(args.output / "training_status.json", {"status": "running", "iteration": iteration, "wall_seconds": time.perf_counter() - started})

    upstream.training_report = report
    write_json(args.output / "training_status.json", {"status": "running", "iteration": 0, "pid": os.getpid(), "started_unix": time.time()})
    try:
        upstream.training(model, optimizer, pipe, checkpoints, checkpoints,
                          [i for i in (7000, 15000, args.iterations) if i <= args.iterations],
                          str(args.checkpoint) if args.checkpoint else None, -1)
        torch.cuda.synchronize()
        write_json(args.output / "training_status.json", {
            "status": "complete", "iteration": args.iterations, "wall_seconds": time.perf_counter() - started,
            "validation_seconds": validation_seconds, "training_gpu_seconds": training_gpu_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "completed_unix": time.time()})
    except BaseException as error:
        write_json(args.output / "training_status.json", {"status": "failed", "iteration": latest_iteration,
            "error": repr(error), "traceback": traceback.format_exc(), "wall_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        raise


if __name__ == "__main__":
    main()
