#!/usr/bin/env python3
"""Common-boundary timing of the frozen Part 1 RGB initializers.

Run only under run_gpu.sh, in a fresh process for every measured repetition.
Preflight imports, integrity checks and image staging are outside T_init.
T_init includes fresh model/algorithm loading, required preprocessing, complete
geometry prediction/SfM, point conversion, normalization and standard export.
Existing baseline directories are never overwritten.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

import p1_initialize as base
import p1_da3_initialize as da3
from p1_geometry import validate_camera
from p1_train_support import require_single_gpu_environment, validate_split_content

SOURCE_COMMITS = {"vggt": "a288dd0f14786c93483e45524328726ab7b1b4ce",
                  "omega": "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6"}
SCENES = {"re10k-1", "dl3dv-2", "waymo-405841", "mip360-counter", "mip360-stump"}
DA3_CHECKPOINT = "checkpoints/hf/depth-anything--DA3-GIANT-1.1/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class InitTimer:
    """Disjoint synchronized wall-clock accounting, including nested exclusions."""
    def __init__(self, synchronize, clock=time.perf_counter):
        self.sync, self.clock = synchronize, clock
        self.started = self.finished = None
        self.exclusions = {}
        self.depth = 0

    def start(self):
        if self.started is not None:
            raise RuntimeError("Initialization timer already started")
        self.sync()
        self.started = self.clock()

    @contextmanager
    def excluded(self, label):
        if self.started is None or self.finished is not None:
            raise RuntimeError("Exclusion requires an active initialization timer")
        outer = self.depth == 0
        if outer:
            self.sync()
            started = self.clock()
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            if outer:
                self.sync()
                duration = self.clock() - started
                if duration < 0:
                    raise RuntimeError("Nonmonotonic wall clock")
                self.exclusions[label] = self.exclusions.get(label, 0.0) + duration

    def finish(self):
        if self.started is None or self.finished is not None or self.depth:
            raise RuntimeError("Invalid initialization timer finish")
        self.sync()
        self.finished = self.clock()
        wall = self.finished - self.started
        excluded = sum(self.exclusions.values())
        if wall < 0 or excluded > wall:
            raise RuntimeError("Invalid timing partition")
        return {"init_seconds": wall - excluded, "initialization_wall_seconds": wall,
                "excluded_diagnostic_seconds": excluded,
                "excluded_breakdown_seconds": dict(self.exclusions),
                "accounting_residual_seconds": wall - (wall - excluded) - excluded}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("P4_ROOT", ".")))
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--method", choices=("colmap", "vggt", "omega", "da3"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--confidence-drop", type=float, default=.2)
    parser.add_argument("--colmap-matching", choices=("sequential", "exhaustive"), default="sequential")
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--quadratic-overlap", action="store_true")
    parser.add_argument("--loop-endpoints", type=int, default=0)
    parser.add_argument("--da3-ref-view-strategy", choices=("middle", "saddle_balanced"))
    parser.add_argument("--checkpoint", type=Path, default=Path(DA3_CHECKPOINT))
    parser.add_argument("--checkpoint-lock", type=Path, default=Path("configs/part1-da3-source-assets.json"))
    args = parser.parse_args(argv)
    if (args.seed, args.max_points, args.confidence_drop, args.overlap) != (42, 100000, .2, 10):
        raise ValueError("Runtime measurement must preserve seed 42, 100k cap, .2 confidence drop and overlap 10")
    # Match the original base adapter's frozen defaults; unsupported controls
    # are not exposed by this timing-only entrypoint.
    args.colmap_device = "cuda"
    args.colmap_camera_model = "SIMPLE_PINHOLE"
    args.colmap_intrinsics = "estimate"
    args.colmap_init_images = None
    args.colmap_max_features = 8192
    args.colmap_max_runtime_seconds = 1800
    args.extra_pairs = None
    args.resume = False
    args.max_frames = 0
    args.vggt_reference = "first"
    args.vggt_deduplicate_exact_rgb = False
    return args


def checked(root, path, *, must_exist=True):
    return da3.checked(root, path, "Runtime initialization path", must_exist=must_exist)


def validate_scene_policy(args, scene):
    if scene not in SCENES:
        raise ValueError("Timing batch supports only the five frozen formal scenes")
    mip = scene.startswith("mip360-")
    strategy = "saddle_balanced" if mip else "middle"
    if args.da3_ref_view_strategy is None:
        args.da3_ref_view_strategy = strategy
    if args.method == "da3" and args.da3_ref_view_strategy != strategy:
        raise ValueError("DA3 reference-view strategy differs from the formal baseline")
    if args.method == "colmap":
        expected = ("exhaustive", False, 0) if mip else ("sequential", True, 10 if scene == "dl3dv-2" else 0)
        if (args.colmap_matching, args.quadratic_overlap, args.loop_endpoints) != expected:
            raise ValueError("COLMAP pairing differs from the formal scene protocol")
    elif args.loop_endpoints:
        raise ValueError("Endpoint candidates apply only to COLMAP")


def verify_geometry(cameras, xyz, rgb, frames, max_points):
    expected = [f["name"] for f in frames]
    if [c["name"] for c in cameras] != expected:
        raise ValueError("Incomplete or reordered training camera registration")
    xyz, rgb = np.asarray(xyz), np.asarray(rgb)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not 0 < len(xyz) <= max_points:
        raise ValueError("Invalid initialized point count/shape")
    if rgb.shape != xyz.shape or rgb.dtype != np.uint8 or not np.isfinite(xyz).all():
        raise ValueError("Invalid colors or nonfinite initialized points")
    for camera, frame in zip(cameras, frames):
        validate_camera(np.asarray(camera["K"]), np.asarray(camera["c2w"]))
        if (camera["width"], camera["height"]) != (frame["width"], frame["height"]):
            raise ValueError("Camera image dimensions changed")


def verify_network_assets(args):
    name = "vggt" if args.method == "vggt" else "vggt-omega"
    repository = checked(args.root, Path("external") / name)
    if base.git_commit(repository) != SOURCE_COMMITS[args.method]:
        raise ValueError("Network source commit differs from formal baseline")
    changed = subprocess.check_output(["git", "-C", str(repository), "status", "--porcelain", "--untracked-files=no"], text=True)
    if changed.strip():
        raise ValueError("Network tracked source has local changes")
    checkpoint, expected = base.checkpoint_path(args.root, args.method)
    checkpoint = da3.independent_file(args.root, checkpoint, "Network checkpoint")
    if digest(checkpoint) != expected:
        raise ValueError("Network checkpoint digest changed")
    return repository, checkpoint, expected


def preflight_method(args, torch):
    """Import code and verify weights, but never construct/load a model."""
    if args.method == "colmap":
        import pycolmap
        if pycolmap.__version__ != "4.2.1":
            raise ValueError("Expected validated PyCOLMAP 4.2.1")
        return {"source": {"pycolmap": pycolmap.__version__}}
    if args.method in ("vggt", "omega"):
        repository, checkpoint, checksum = verify_network_assets(args)
        sys.path.insert(0, str(repository))
        modules = (["safetensors.torch", "vggt.models.vggt", "vggt.utils.load_fn", "vggt.utils.pose_enc", "vggt.utils.geometry"]
                   if args.method == "vggt" else ["vggt_omega.models", "vggt_omega.utils.load_fn", "vggt_omega.utils.pose_enc"])
        for name in modules:
            module = importlib.import_module(name)
            if name.startswith(("vggt.", "vggt_omega.")):
                path = Path(module.__file__).resolve()
                if not path.is_relative_to(repository):
                    raise ValueError("Imported network module outside the pinned project source")
        return {"checkpoint": checkpoint, "checkpoint_sha256": checksum, "repository": repository,
                "source": {"commit": SOURCE_COMMITS[args.method], "checkpoint": str(checkpoint),
                           "checkpoint_verified_sha256": checksum}}
    source, checkpoint, record = da3.verify_assets(args.root, Path("external/depth-anything-3"), args.checkpoint, args.checkpoint_lock)
    sys.path.insert(0, str(source / "src"))
    import cv2
    import depth_anything_3.api as api
    if Path(api.__file__).resolve() != (source / "src/depth_anything_3/api.py").resolve():
        raise ValueError("Imported DA3 API outside the pinned project source")
    cv2.setNumThreads(1)
    return {"checkpoint": checkpoint, "model_class": api.DepthAnything3, "source": record}


@contextmanager
def baseline_hooks(timer, assets):
    """Keep baseline geometry verbatim while excluding wrapper diagnostics."""
    original_save, original_audit = base.save_json, base.audit_network_export
    def save(*args, **kwargs):
        with timer.excluded("adapter_metadata_io"):
            return original_save(*args, **kwargs)
    def audit(*args, **kwargs):
        with timer.excluded("export_equivalence_audit"):
            return original_audit(*args, **kwargs)
    with ExitStack() as stack:
        stack.enter_context(patch.object(base, "save_json", save))
        stack.enter_context(patch.object(base, "progress", lambda *args, **kwargs: None))
        stack.enter_context(patch.object(base, "audit_network_export", audit))
        if "checkpoint_sha256" in assets:
            stack.enter_context(patch.object(base, "checkpoint_path", lambda *args: (assets["checkpoint"], assets["checkpoint_sha256"])))
            stack.enter_context(patch.object(base, "git_commit", lambda path: assets["source"]["commit"]))
        yield


def da3_geometry(args, frames, assets, torch, report):
    begin = time.perf_counter()
    model = assets["model_class"].from_pretrained(str(assets["checkpoint"]), strict=True).eval().to("cuda")
    if model.model_name != "da3-giant":
        raise ValueError("Unexpected DA3 architecture")
    processor = da3.FourWorkerInputProcessor(model.input_processor, torch.set_num_threads)
    model.input_processor = processor
    torch.cuda.synchronize()
    report["timing_seconds"]["load_model"] = time.perf_counter() - begin
    begin = time.perf_counter()
    with torch.inference_mode():
        prediction = model.inference(image=[f["image_path"] for f in frames], extrinsics=None, intrinsics=None,
            process_res=504, process_res_method="upper_bound_resize", ref_view_strategy=args.da3_ref_view_strategy,
            use_ray_pose=True, infer_gs=False, export_dir=None)
    torch.cuda.synchronize()
    report["timing_seconds"]["inference"] = time.perf_counter() - begin
    report["inference_breakdown_seconds"] = {"preprocessing_included_in_inference": processor.elapsed_seconds}
    del model
    torch.cuda.empty_cache()
    begin = time.perf_counter()
    cameras, xyz, rgb, filtering = da3.prediction_to_geometry(frames, prediction,
        max_points=args.max_points, confidence_drop=args.confidence_drop, seed=args.seed)
    del prediction
    report["filtering"] = filtering
    report["timing_seconds"]["filter_unproject"] = time.perf_counter() - begin
    return cameras, xyz, rgb


def run(args):
    entered = time.perf_counter()
    require_single_gpu_environment()
    args.root = args.root.resolve()
    args.scene = checked(args.root, args.scene)
    args.output = checked(args.root, args.output, must_exist=False)
    if args.output == args.root or "part1-runtime" not in args.output.relative_to(args.root).as_posix():
        raise ValueError("Timing output must be a dedicated part1-runtime directory")
    if (args.root / "configs/resource-migration.pending").exists():
        raise RuntimeError("Wait for resource migration to finish")
    # Reserving the output itself is atomic. Existing or failed runs are retained.
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = {"schema_version": 1, "kind": "initialization", "status": "running", "pid": os.getpid(),
               "method": args.method, "seed": args.seed, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
               "scope": "Verified/staged local train RGB and imported runtime ready; fresh model/algorithm load through common camera/point export. Model loading included; integrity checks, staging and wrapper diagnostics excluded.",
               "cache_policy": "Fresh process/model and fresh output database each repetition; file pages may be warm after identical integrity checking; no system cache flush.",
               "gpu_guard_wait_included": False, "init_seconds": None}
    report = {"schema_version": 1, "status": "running", "method": args.method, "smoke": False,
              "seed": args.seed, "pid": os.getpid(), "timing_seconds": {}}
    timer = None
    try:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "4"
        scene = json.loads(args.scene.read_text(encoding="utf-8"))
        validate_scene_policy(args, scene["scene"])
        validate_split_content(scene["frames"], project_root=args.root, split_protocol=scene.get("split_protocol"))
        frames = base.train_frames(scene, args.root)
        base.validate_colmap_intrinsics_mode(args)
        base.validate_colmap_matching_mode(args)
        base.validate_colmap_initial_pair(args, frames)
        base.endpoint_pairs(frames, args.loop_endpoints)
        da3.copy_training_images(args.root, frames, args.output)
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1 if args.method == "da3" else 4)
        torch.cuda.set_device(0)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one guarded CUDA device must be visible")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
        assets = preflight_method(args, torch)
        # Importing method modules belongs to preflight; reset RNG afterwards so
        # import side effects cannot change the frozen prediction seed.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        runtime.update(scene=scene["scene"], gpu_name=torch.cuda.get_device_name(0), torch=torch.__version__,
            manifest_sha256=digest(args.scene), source=assets["source"],
            script_sha256={name: digest(Path(__file__).parent / name) for name in (
                "p1_runtime_initialize.py", "p1_initialize.py", "p1_da3_initialize.py", "p1_colmap_io.py", "p1_geometry.py")})
        report.update(scene=scene["scene"], input_manifest=str(args.scene), input_manifest_sha256=runtime["manifest_sha256"],
            input_names=[f["name"] for f in frames], num_input_images=len(frames), source=assets["source"],
            cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
            config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
        if args.method == "da3":
            report.update(variant="ray_pose", pose_decoder="ray", model_repo=da3.MODEL_REPO,
                reference_intrinsics_used_for_initialization=False, reference_poses_used_for_initialization=False,
                model_config={**da3.SETTINGS, "use_ray_pose": True, "ref_view_strategy": args.da3_ref_view_strategy})
        base.save_json(args.output / "status.json", report)
        base.save_json(args.output / "runtime.json", runtime)
        timer = InitTimer(torch.cuda.synchronize)
        timer.start()
        runtime["preflight_seconds"] = timer.started - entered
        with baseline_hooks(timer, assets):
            if args.method == "da3":
                cameras, xyz, rgb = da3_geometry(args, frames, assets, torch, report)
            else:
                initialize = base.colmap_initialize if args.method == "colmap" else base.network_initialize
                cameras, xyz, rgb = initialize(args, frames, args.output, report)
        cameras, xyz, normalization = base.normalize_scene_gauge(cameras, xyz, target_extent=10.0)
        with timer.excluded("structural_validation"):
            verify_geometry(cameras, xyz, rgb, frames, args.max_points)
        export_begin = time.perf_counter()
        base.write_ply(args.output / "points.ply", xyz, rgb)
        base.write_colmap_text(args.output / "sparse/0", cameras, xyz, rgb)
        base.save_json(args.output / "cameras.json", {"schema_version": 1, "scene": scene["scene"],
            "method": args.method, "coordinate_convention": "OpenCV c2w; x right y down z forward",
            "cameras": cameras, "missing_images": [], "scene_normalization": normalization})
        report["timing_seconds"]["export"] = time.perf_counter() - export_begin
        runtime.update(timer.finish())
        runtime.update(status="complete", cpu_threads=4, num_input_images=len(frames),
            initial_points=len(xyz), registration_rate=1.0,
            model_loading_included=True, native_library_internal_logging_included=True)
        report.update(status="complete", num_registered_images=len(cameras), registration_rate=1.0,
            missing_images=[], num_initial_points=len(xyz), scene_normalization=normalization,
            runtime_measurement="runtime.json", timing_scope=runtime["scope"],
            timing_components_note="Helper phase timings are diagnostic subranges; total is the synchronized common interval minus explicit exclusions in runtime.json. Do not sum helper fields to reconstruct total.")
        report["timing_seconds"]["total"] = runtime["init_seconds"]
        # These are post-timing audits, not a new model inference.
        runtime["output_sha256"] = {name: digest(args.output / name) for name in ("cameras.json", "points.ply")}
        runtime["postflight_seconds"] = time.perf_counter() - timer.finished
        runtime["wall_through_postflight_seconds"] = time.perf_counter() - entered
        base.save_json(args.output / "status.json", report)
        base.save_json(args.output / "runtime.json", runtime)
        print(json.dumps({"status": "complete", "scene": scene["scene"], "method": args.method,
                          "init_seconds": runtime["init_seconds"], "output": str(args.output)}), flush=True)
        return runtime
    except BaseException as error:
        runtime.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                       wall_until_failure_seconds=time.perf_counter() - entered)
        report.update(status="failed", error=repr(error))
        base.save_json(args.output / "status.json", report)
        base.save_json(args.output / "runtime.json", runtime)
        raise


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
