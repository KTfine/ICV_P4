#!/usr/bin/env python3
"""Fixed-3k 3DGS from the existing 15k-study initialization, with dense early observations.

Launch only through run_gpu.sh. The pinned upstream optimization function is
called unchanged. Validation and file reporting pause the synchronized core
clock. Intermediate model export, final export and diagnostics have distinct
categories. Validation selects a saved model only after all 3k steps finish;
there is no early stopping. The existing 15k recipe and initialization remain
unchanged, including its original 30k learning-rate and 15k density schedules.
Diagnostic callbacks preserve all training RNG states.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from p1_budget15_clock import RuntimeClock
from p1_train import validate_expected_training
from p1_train_support import (PROJECT_ROOT, build_camera, file_hash, initialization_context,
    project_path, read_protocol, reference_camera_in_prediction,
    require_single_gpu_environment, write_json)

UPSTREAM_COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"
CHECKPOINTS = list(range(100, 1001, 100)) + list(range(1200, 3001, 200))
BASELINE_CHECKPOINTS = [1000, 3000, 5000, 7000, 9000, 11000, 13000, 15000]
TIMING_SCOPE = {
    "gs_seconds": "From validated/preloaded manifest and predicted camera metadata: training RGB loading, camera creation, point-cloud loading, Gaussian/optimizer setup and complete fixed 3k upstream optimization, including optimizer updates, densification, pruning and required transfers. Paused during diagnostics and all model exports.",
    "final_save_seconds": "Exactly one final inference-model PLY plus SH metadata export. No optimizer resume checkpoint.",
    "intermediate_save_seconds": "The nineteen renderable PLY and SH metadata exports before 3k, excluded from reconstruction runtime and recorded separately.",
    "excluded_diagnostics_seconds": "Sampled loss extraction/report files, validation camera construction, validation rendering/metrics, three fixed validation image pairs per node and validation/status reporting.",
    "preflight_excluded": "Source/recipe/input hash and split-content validation, metadata reads and reference-only alignment, imports/device setup, output manifest copies and protocol registration happen before the interval.",
    "boundaries": "perf_counter wall time with CUDA synchronize before each category transition; synchronization is charged to outgoing work. No per-iteration synchronization added.",
    "upstream_bookkeeping": "Upstream scalar EMA loss, event bookkeeping and callback dispatch remain unchanged; progress display, TensorBoard and upstream console output are disabled.",
    "test": "No final test rendering/metrics in this command; evaluation is a separate guarded job.",
    "checkpoint_policy": "Models every100 steps from100 to1000, then every200 steps from1200 to3000. Choose maximum validation PSNR among these twenty, earliest step for ties, after the fixed budget finishes; no early stop or test-based selection.",
    "schedule": "Stopping budget is 3000. Position learning-rate max steps remains 30000 and densification ends at 15000; the existing 15k-study optimizer recipe is not rescaled.",
    "rng": "Python, NumPy, Torch CPU and CUDA RNG states are restored after every diagnostic callback so denser validation cannot change training sampling.",
}


class NullProgress:
    def __init__(self, *_args, **_kwargs):
        pass
    def set_postfix(self, *_args, **_kwargs):
        pass
    def update(self, *_args, **_kwargs):
        pass
    def close(self):
        pass


class NullOutput:
    def write(self, text):
        return len(text)
    def flush(self):
        pass


def validate_baseline_recipe(baseline, *, model, optimizer, pipeline, seed, resolved, input_hashes):
    if baseline.get("checkpoint") is not None or baseline.get("initialization_context") is not None:
        raise ValueError("Runtime baseline must be an unresumed default RGB-only run")
    if baseline.get("camera_optimization") is not False or baseline.get("exposure_optimization") is not False:
        raise ValueError("Original baseline must freeze cameras and exposure")
    if baseline.get("validation_iterations") != BASELINE_CHECKPOINTS:
        raise ValueError("Unexpected original validation nodes")
    if baseline["optimization"]["iterations"] != 15000 or optimizer.iterations != 3000:
        raise ValueError("Expected the completed 15k recipe truncated at 3k")
    if optimizer.position_lr_max_steps != 30000 or optimizer.densify_until_iter != 15000:
        raise ValueError("Do not rescale the original learning-rate or density schedule")
    original_resolved = baseline["resolved_training_configuration"]
    if original_resolved["iterations"] != 15000 or original_resolved["validation_iterations"] != BASELINE_CHECKPOINTS:
        raise ValueError("Unexpected original budget/checkpoint protocol")
    allowed_optimizer = {**baseline["optimization"], "iterations": 3000}
    allowed_resolved = {**original_resolved, "iterations": 3000, "validation_iterations": CHECKPOINTS}
    checks = {"optimization": (vars(optimizer), allowed_optimizer),
              "pipeline": (vars(pipeline), baseline["pipeline"]),
              "seed": (seed, baseline["seed"]),
              **{key + "_sha256": (input_hashes[key], baseline[key + "_sha256"])
                 for key in ("manifest", "cameras", "points")},
              "resolved_training_configuration": (resolved, allowed_resolved)}
    ignored = {"source_path", "model_path"}
    checks["model"] = ({k: v for k, v in vars(model).items() if k not in ignored},
                       {k: v for k, v in baseline["model"].items() if k not in ignored})
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError("Runtime baseline recipe mismatch: " + name)


def select_best_validation(records):
    """Choose only among the complete prespecified validation nodes, never test."""
    if [row.get("iteration") for row in records] != CHECKPOINTS:
        raise ValueError("All twenty validation nodes must be present in order")
    for row in records:
        if row.get("split") != "val":
            raise ValueError("Checkpoint selection requires validation metrics")
        for key in ("psnr", "ssim", "gs_seconds"):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]):
                raise ValueError("Missing or nonfinite validation measurement: " + key)
        if row["gs_seconds"] < 0:
            raise ValueError("Negative cumulative training time")
    best = max(records, key=lambda row: (row["psnr"], -row["iteration"]))
    return {"iteration": best["iteration"], "psnr": best["psnr"], "ssim": best["ssim"],
            "gs_seconds": best["gs_seconds"], "split": "val",
            "selection_policy": "Highest validation PSNR among twenty prespecified nodes; earliest step on ties. Selected after completing 3k, not early stopping.",
            "candidates": [{key: row[key] for key in ("iteration", "psnr", "ssim", "gs_seconds")} for row in records]}


def validate_output_namespace(output, root=PROJECT_ROOT):
    relative = Path(output).resolve().relative_to(Path(root).resolve())
    if relative.parts[:2] != ("outputs", "part1-early3k-v1") or len(relative.parts) < 3:
        raise ValueError("Use a fresh per-run directory under outputs/part1-early3k-v1")


@contextmanager
def preserve_training_rng(torch):
    """Keep observation frequency independent from training random draws."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_states)


def verified_camera(frame, K, c2w, uid):
    # read_protocol has already checked every image before the timed interval.
    # Avoid counting repeated integrity hashing as camera/data preparation.
    prepared = {k: v for k, v in frame.items() if k != "image_sha256"}
    return build_camera(prepared, K, c2w, uid)


def runtime_scene_class(prepared, initialization, clock, torch, final_iteration, checkpoint_timings=None):
    manifest, predicted, train_frames, alignment, registration = prepared

    class RuntimeScene:
        def __init__(self, args, gaussians, load_iteration=None, shuffle=True, resolution_scales=(1.0,)):
            from scene.dataset_readers import fetchPly
            if load_iteration is not None or tuple(resolution_scales) != (1.0,):
                raise ValueError("Fresh native-resolution training is required")
            self.model_path = str(args.model_path)
            self.gaussians, self.loaded_iter = gaussians, None
            self.manifest, self.alignment, self.registration = manifest, alignment, registration
            self.train_cameras = [verified_camera(f, predicted[f["name"]]["K"], predicted[f["name"]]["c2w"], i)
                                  for i, f in enumerate(train_frames)]
            self.test_cameras = None
            centers = np.asarray([predicted[f["name"]]["c2w"] for f in train_frames])[:, :3, 3]
            self.cameras_extent = float(1.1 * np.max(np.linalg.norm(centers - centers.mean(0), axis=1)))
            if not math.isfinite(self.cameras_extent) or self.cameras_extent < 1e-8:
                raise ValueError("Degenerate camera extent")
            if shuffle:
                random.shuffle(self.train_cameras)
            gaussians.create_from_pcd(fetchPly(str(initialization / "points.ply")), self.train_cameras, self.cameras_extent)
            gaussians._exposure.requires_grad_(False)
            torch.cuda.synchronize()

        def save(self, iteration):
            if iteration not in CHECKPOINTS or final_iteration != CHECKPOINTS[-1]:
                raise ValueError("Only prespecified 3k-budget model exports are allowed")
            category = "final_save" if iteration == final_iteration else "intermediate_save"
            field = "final_save_seconds" if iteration == final_iteration else "intermediate_save_seconds"
            with clock.region(category):
                before = clock.snapshot()
                directory = Path(self.model_path) / "point_cloud" / f"iteration_{iteration}"
                directory.mkdir(parents=True, exist_ok=False)
                self.gaussians.save_ply(str(directory / "point_cloud.ply"))
                write_json(directory / "metadata.json", {"iteration": iteration,
                    "active_sh_degree": self.gaussians.active_sh_degree,
                    "gaussian_count": int(len(self.gaussians.get_xyz)), "saved_at_unix": time.time()})
            if checkpoint_timings is not None:
                with clock.region("diagnostics"):
                    elapsed = clock.snapshot()[field] - before[field]
                    checkpoint_timings[str(iteration)] = {"iteration": iteration,
                        "gs_seconds_at_save": before["gs_seconds"], "model_save_seconds": elapsed,
                        "gs_plus_model_save_seconds": before["gs_seconds"] + elapsed,
                        "time_position": "Saved model is the validation state before this iteration's optimizer/densification"}

        def getTrainCameras(self, scale=1.0):
            if scale != 1.0:
                raise ValueError("Unexpected camera scale")
            return self.train_cameras

        def getTestCameras(self, scale=1.0):
            if scale != 1.0 or clock.category != "diagnostics":
                raise ValueError("Validation must stay outside core timing")
            if self.test_cameras is None:
                self.test_cameras = []
                for frame in manifest["frames"]:
                    if frame["split"] == "val":
                        self.test_cameras.append(verified_camera(frame, frame.get("K_ref", frame["K"]),
                            reference_camera_in_prediction(frame.get("c2w_ref", frame["c2w"]), alignment), len(self.test_cameras)))
            return self.test_cameras

    return RuntimeScene


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "initialization", "output", "expected-protocol", "baseline-protocol"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("external/gaussian-splatting"))
    parser.add_argument("--iterations", type=int, choices=(3000,), default=3000)
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--cpu-threads", type=int, choices=(4,), default=4)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    require_single_gpu_environment()
    for key in ("manifest", "initialization", "repo", "expected_protocol", "baseline_protocol"):
        setattr(args, key, project_path(getattr(args, key), key))
    args.output = project_path(args.output, "runtime output", must_exist=False)
    validate_output_namespace(args.output)
    if args.output.exists():
        raise FileExistsError("Runtime output must be a fresh directory")
    if initialization_context(args.initialization, args.manifest) is not None:
        raise ValueError("Runtime measurement is limited to default initialization")
    expected = json.loads(args.expected_protocol.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline_protocol.read_text(encoding="utf-8"))
    prepared = read_protocol(args.manifest, args.initialization)
    if prepared[4]["registration_rate"] != 1.0:
        raise ValueError("Expected all training cameras registered")
    if prepared[0]["scene"] not in ("re10k-1", "dl3dv-2", "waymo-405841"):
        raise ValueError("Only the three base scenes are retrained")
    if not any(f["split"] == "val" for f in prepared[0]["frames"]):
        raise ValueError("The early3k training study requires a validation split")
    commit = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("Wrong upstream 3DGS commit")
    changed = subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain", "--",
                                      "train.py", "arguments", "scene", "gaussian_renderer", "utils"], text=True)
    if changed.strip():
        raise ValueError("Pinned upstream compute source has uncommitted changes")
    hashes = {"manifest": file_hash(args.manifest), "cameras": file_hash(args.initialization / "cameras.json"),
              "points": file_hash(args.initialization / "points.ply")}
    if (project_path(baseline["initialization"], "baseline initialization") != args.initialization
            or project_path(baseline["manifest"], "baseline manifest") != args.manifest):
        raise ValueError("Reuse the exact 15k-study initialization and image manifest")
    baseline_status = json.loads((args.baseline_protocol.parent / "training_status.json").read_text())
    if baseline_status.get("status") != "complete" or baseline_status.get("iteration") != 15000:
        raise ValueError("Comparison baseline must be the completed 15k training run")
    sys.path.insert(0, str(args.repo))
    from arguments import ModelParams, OptimizationParams, PipelineParams
    defaults = argparse.ArgumentParser()
    model_group, opt_group, pipe_group = ModelParams(defaults), OptimizationParams(defaults), PipelineParams(defaults)
    options = defaults.parse_args([])
    options.source_path, options.model_path = str(args.initialization), str(args.output)
    options.resolution, options.data_device, options.eval = 1, "cpu", True
    options.train_test_exp, options.depths, options.sh_degree = False, "", 3
    options.iterations = args.iterations
    # This is a shorter prefix, not a rescaled optimization recipe.
    if options.position_lr_max_steps != 30000 or options.densify_until_iter != 15000:
        raise ValueError("Upstream learning-rate or density schedule changed")
    options.depth_l1_weight_init = options.depth_l1_weight_final = 0.0
    options.exposure_lr_init = options.exposure_lr_final = 0.0
    model, optimizer, pipe = model_group.extract(options), opt_group.extract(options), pipe_group.extract(options)
    resolved = validate_expected_training(expected, iterations=args.iterations, seed=args.seed,
                                         model=model, optimizer=optimizer, checkpoints=CHECKPOINTS)
    if expected["training"].get("checkpoint_iterations") != CHECKPOINTS or expected["training"].get("position_lr_max_steps") != 30000:
        raise ValueError("Expected protocol must explicitly pin all model saves and the 30k LR schedule")
    validate_baseline_recipe(baseline, model=model, optimizer=optimizer, pipeline=pipe, seed=args.seed,
                             resolved=resolved, input_hashes=hashes)
    import torch
    import train as upstream
    from PIL import Image
    from utils.loss_utils import ssim
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(args.cpu_threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = False
    clock = RuntimeClock(torch.cuda.synchronize)
    checkpoint_timings = {}
    upstream.Scene = runtime_scene_class(prepared, args.initialization, clock, torch, args.iterations, checkpoint_timings)
    upstream.network_gui.try_connect = lambda: None
    upstream.FUSED_SSIM_AVAILABLE = False
    upstream.prepare_output_and_logger = lambda dataset: None
    upstream.tqdm = NullProgress
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "alignment.json", prepared[3])
    write_json(args.output / "registration.json", prepared[4])
    shutil.copyfile(args.initialization / "points.ply", args.output / "input.ply")
    protocol = {"manifest": str(args.manifest), "manifest_sha256": hashes["manifest"],
        "initialization": str(args.initialization), "cameras_sha256": hashes["cameras"], "points_sha256": hashes["points"],
        "upstream_repo": str(args.repo), "seed": args.seed, "expected_protocol": str(args.expected_protocol),
        "expected_protocol_sha256": file_hash(args.expected_protocol), "baseline_protocol": str(args.baseline_protocol),
        "baseline_protocol_sha256": file_hash(args.baseline_protocol), "resolved_training_configuration": resolved,
        "optimization": vars(optimizer), "pipeline": vars(pipe), "model": vars(model),
        "validation_iterations": CHECKPOINTS, "test_rgb_used_for_training": False,
        "save_iterations": CHECKPOINTS, "selection_metric": "validation PSNR; earliest step on ties",
        "budget_change": "3000 steps; observe every100 to1000 and every200 thereafter; same initialization and position_lr_max_steps=30000, densify_until_iter=15000 as the completed15k baseline",
        "diagnostic_rng_preserved": True,
        "exposure_optimization": False, "camera_optimization": False,
        "reference_pose_usage": "global alignment on training cameras for evaluation only",
        "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "gpu_name": torch.cuda.get_device_name(0),
        "projection": "full pinhole K with integer pixel-center convention", "checkpoint": None,
        "cpu_threads": args.cpu_threads, "runtime_measurement": True, "timing_scope": TIMING_SCOPE}
    write_json(args.output / "training_protocol.json", protocol)
    latest = 0
    validation_seconds = 0.0
    validation_records = []

    def report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations,
               scene, render_func, render_args, train_test_exp):
        nonlocal latest, validation_seconds
        latest = iteration
        if iteration % 100 != 0 and iteration not in CHECKPOINTS:
            return
        with clock.region("diagnostics"), preserve_training_rng(torch):
            timing = clock.snapshot()
            loss_value, l1_value = float(loss.item()), float(Ll1.item())
            if not math.isfinite(loss_value) or not math.isfinite(l1_value):
                raise RuntimeError("Nonfinite training loss")
            record = {"iteration": iteration, "loss": loss_value, "l1": l1_value,
                      "wall_seconds": timing["loop_wall_seconds"], "gs_seconds": timing["gs_seconds"],
                      "gaussian_count": int(len(scene.gaussians.get_xyz))}
            with (args.output / "training_curve.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
            if iteration not in CHECKPOINTS:
                return
            started_val = time.perf_counter()
            rows = []
            val_cameras = scene.getTestCameras()
            preview_indices = set(np.linspace(0, len(val_cameras) - 1, min(3, len(val_cameras)), dtype=int).tolist())
            preview_images = []
            preview_dir = args.output / "validation" / f"iteration_{iteration}"
            preview_dir.mkdir(parents=True, exist_ok=False)
            for camera_index, camera in enumerate(val_cameras):
                predicted = render_func(camera, scene.gaussians, *render_args)["render"].clamp(0, 1)
                target = camera.original_image.to(predicted.device).clamp(0, 1)
                mse = torch.mean((predicted - target) ** 2)
                rows.append({"name": camera.image_name, "psnr": float((-10 * torch.log10(mse.clamp_min(1e-12))).item()),
                             "ssim": float(ssim(predicted, target).item())})
                if camera_index in preview_indices:
                    image_paths = {}
                    for label, tensor in (("render", predicted), ("target", target)):
                        image_path = preview_dir / (Path(camera.image_name).stem + "_" + label + ".png")
                        array = (tensor.detach().permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                        Image.fromarray(array).save(image_path)
                        image_paths[label] = image_path.relative_to(args.output).as_posix()
                    preview_images.append({"name": camera.image_name, **image_paths})
                del predicted, target
            torch.cuda.synchronize()
            duration = time.perf_counter() - started_val
            validation_seconds += duration
            validation_record = {
                "iteration": iteration, "split": "val", "views": rows,
                "psnr": float(np.mean([r["psnr"] for r in rows])) if rows else None,
                "ssim": float(np.mean([r["ssim"] for r in rows])) if rows else None,
                "wall_seconds": timing["loop_wall_seconds"], "gs_seconds": timing["gs_seconds"],
                "validation_seconds": duration, "gaussian_count": record["gaussian_count"],
                "preview_images": preview_images,
                "intermediate_save_seconds_so_far": timing["intermediate_save_seconds"],
                "excluded_diagnostics_seconds_so_far": timing["excluded_diagnostics_seconds"],
                "time_position": "pre-validation, pre-upstream optimizer/densification for this iteration"}
            if not all(math.isfinite(row[key]) for row in rows for key in ("psnr", "ssim")):
                raise RuntimeError("Nonfinite validation metric")
            validation_records.append(validation_record)
            write_json(args.output / "validation" / f"iteration_{iteration}.json", validation_record)
            write_json(args.output / "training_status.json", {"status": "running", "pid": os.getpid(),
                       "iteration": iteration, "wall_seconds": clock.snapshot()["loop_wall_seconds"]})

    upstream.training_report = report
    source_files = {"early3k_train": Path(__file__), "budget15_clock": Path(__file__).with_name("p1_budget15_clock.py"),
                    "train_recipe": Path(__file__).with_name("p1_train.py"), "train_support": Path(__file__).with_name("p1_train_support.py"),
                    "upstream_train": args.repo / "train.py", "upstream_arguments": args.repo / "arguments/__init__.py"}
    provenance = {"schema_version": 1, "scene": prepared[0]["scene"], "status": "running", "pid": os.getpid(),
        "iterations": args.iterations, "seed": args.seed, "input_sha256": hashes,
        "gpu_uuid": protocol["gpu_uuid"], "gpu_name": protocol["gpu_name"], "cpu_threads": args.cpu_threads,
        "upstream_commit": commit, "sources": {k: {"path": str(p), "sha256": file_hash(p)} for k, p in source_files.items()},
        "timing_scope": TIMING_SCOPE, "baseline_protocol_sha256": protocol["baseline_protocol_sha256"],
        "protocol_sha256": file_hash(args.output / "training_protocol.json"), "started_unix": time.time()}
    write_json(args.output / "runtime.json", provenance)
    write_json(args.output / "training_status.json", {"status": "running", "iteration": 0, "pid": os.getpid(), "started_unix": time.time()})
    try:
        clock.start()
        with redirect_stdout(NullOutput()):
            upstream.training(model, optimizer, pipe, CHECKPOINTS, CHECKPOINTS, [], None, -1)
        timing = clock.stop()
        if latest != args.iterations or timing["final_save_seconds"] <= 0:
            raise RuntimeError("Training/final export did not complete")
        model_path = args.output / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise RuntimeError("Final model missing")
        if set(checkpoint_timings) != {str(step) for step in CHECKPOINTS}:
            raise RuntimeError("One or more checkpoint exports are missing")
        for step in CHECKPOINTS:
            folder = args.output / "point_cloud" / f"iteration_{step}"
            if not (folder / "point_cloud.ply").is_file() or not (folder / "metadata.json").is_file():
                raise RuntimeError("Missing saved checkpoint: " + str(step))
        best = select_best_validation(validation_records)
        saved = checkpoint_timings[str(best["iteration"])]
        best.update(runtime_at_step={"gs_seconds": best["gs_seconds"],
            "model_save_seconds": saved["model_save_seconds"],
            "gs_plus_model_save_seconds": best["gs_seconds"] + saved["model_save_seconds"]},
            model_relative_path=f"point_cloud/iteration_{best['iteration']}/point_cloud.ply",
            scene=prepared[0]["scene"], manifest_sha256=hashes["manifest"],
            protocol_sha256=provenance["protocol_sha256"], chosen_after_training_iterations=args.iterations)
        write_json(args.output / "best_validation.json", best)
        write_json(args.output / "checkpoint_runtime.json", checkpoint_timings)
        result = {**provenance, **timing, "status": "complete", "iteration": latest,
                  "final_model": str(model_path), "final_model_bytes": model_path.stat().st_size,
                  "core_plus_final_save_seconds": timing["gs_seconds"] + timing["final_save_seconds"],
                  "checkpoint_timings": checkpoint_timings, "best_validation_iteration": best["iteration"],
                  "best_validation_psnr": best["psnr"], "checkpoint_iterations": CHECKPOINTS,
                  "validation_seconds": validation_seconds, "completed_unix": time.time()}
        write_json(args.output / "runtime.json", result)
        write_json(args.output / "training_status.json", {"status": "complete", "iteration": latest,
            "wall_seconds": timing["loop_wall_seconds"], "gs_seconds": timing["gs_seconds"],
            "final_save_seconds": timing["final_save_seconds"], "validation_seconds": validation_seconds,
            "intermediate_save_seconds": timing["intermediate_save_seconds"],
            "excluded_diagnostics_seconds": timing["excluded_diagnostics_seconds"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "runtime_measurement": True, "completed_unix": result["completed_unix"]})
        print(json.dumps({"status": "complete", "scene": result["scene"], **timing}), flush=True)
    except BaseException as error:
        timing = clock.stop() if clock.started is not None and clock.finished is None else (clock.snapshot() if clock.started is not None else {})
        failure = {**provenance, **timing, "status": "failed", "iteration": latest,
                   "error": repr(error), "traceback": traceback.format_exc(), "completed_unix": time.time()}
        write_json(args.output / "runtime.json", failure)
        write_json(args.output / "training_status.json", {"status": "failed", "iteration": latest,
                   "error": repr(error), "wall_seconds": timing.get("loop_wall_seconds")})
        raise


if __name__ == "__main__":
    main()
