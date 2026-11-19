"""Pinned assets, isolated GPU workers and experiment execution support."""
from __future__ import annotations

import argparse
import contextlib
from contextlib import contextmanager
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from unittest.mock import patch

from dataset import PART2, file_hash, object_hash, validate_recorded_selection, materialize_inputs

CACHE = Path(os.environ.get("CV_PROJECT_CACHE", Path.home() / ".cache" / "cv-project4"))

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_source(path, commit, *, require_submodules=False):
    path = Path(path).resolve()
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise ValueError(f"Expected official commit {commit}, found {actual}: {path}")
    if subprocess.check_output(["git", "-C", str(path), "diff", "HEAD", "--"], text=True):
        raise ValueError(f"Tracked official source was modified: {path}")
    if require_submodules:
        submodules = subprocess.check_output(["git", "-C", str(path), "submodule", "status", "--recursive"], text=True)
        if any(line and line[0] != " " for line in submodules.splitlines()):
            raise ValueError("Initialize all official submodules at their pinned revisions before running models.")
    return path


@contextlib.contextmanager
def upstream_context(root, extra=()):
    previous_directory, previous_path = Path.cwd(), sys.path[:]
    os.chdir(root)
    sys.path[:0] = [str(root), *(str(root / item) for item in extra)]
    try:
        yield
    finally:
        os.chdir(previous_directory)
        sys.path[:] = previous_path


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def seeded_process(seed, target, args, kwargs):
    """A picklable entry point for upstream multiprocessing workers."""
    seed_everything(seed)
    target(*args, **kwargs)


DA3_COMMIT = "40674546e40144452ec93035ac77d762f4b5d16f"
MEGALOC_COMMIT = "5fe0dd697c4a70ba3e23607f6716ab3c606b16db"
WEIGHTS = {
    "DA3-BASE/model.safetensors": "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5",
    "MegaLoc/model.safetensors": "d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8",
}
MONO_SHA256 = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"


def compatible_megaloc(model):
    """Keep official optimal-transport aggregation in FP32 with an FP16 backbone.

    MegaLoc's Sinkhorn normalizer promotes its probabilities to FP32. The
    official i3dgs wrapper casts the whole network to FP16, so its aggregation
    einsum otherwise receives mismatched dtypes. No weights or formulas change.
    """
    import torch

    class Float32Aggregation(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original

        def _apply(self, fn, recurse=True):
            super()._apply(fn, recurse=recurse)
            self.original.float()
            return self

        def forward(self, features):
            return self.original((features[0].float(), features[1].float()))

    model.aggregator.agg = Float32Aggregation(model.aggregator.agg)
    return model


def configure_variable_bootstrap(task):
    """Size official MiniBA buffers/graphs for the cameras selected by upstream.

    The official shelf fallback can select fewer than the configured eight
    cameras. Its fixed-size point-index buffer and captured BA graph otherwise
    fail. Keep its chosen images, point budget, optimizer and iteration count.
    """
    import torch
    from poses.mini_ba import MiniBA
    original_initialize = task.initialize_modules

    def initialize_modules():
        original_initialize()
        initializer = task.pose_initializer
        original_bootstrap = initializer.initialize_bootstrap

        def initialize_bootstrap(descriptors, keyframes, ordered):
            count = len(descriptors)
            if count < 2:
                raise RuntimeError("Official bootstrap selected fewer than two cameras.")
            point_count = task.args.num_pts_miniba_bootstrap
            if initializer.miniba_bootstrap.n_cams != count:
                # Dummy graph-capture inputs must not alter feature-sampling RNG.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    initializer.miniba_bootstrap = MiniBA(
                        count, point_count, count,
                        optimize_focal=not task.args.fix_focal, optimize_3Dpts=True,
                        make_cuda_graph=True, outlier_mad_scale=5.0,
                        outlier_threshold=20 * initializer.max_pnp_error,
                        iters=task.args.iters_miniba_bootstrap,
                    )
            required = point_count // count
            if initializer._bp_aligned.numel() < required:
                initializer._bp_aligned = torch.arange(required, device="cuda")
            return original_bootstrap(descriptors, keyframes, ordered)

        initializer.initialize_bootstrap = initialize_bootstrap

    task.initialize_modules = initialize_modules


def configure_environment():
    """Only set project-local defaults; never modify the system CUDA installation."""
    defaults = {"CUDA_HOME": str(CACHE / "cuda-12.8"), "CUDA_PATH": str(CACHE / "cuda-12.8"),
                "TORCH_HOME": str(CACHE / "torch"), "HF_HOME": str(CACHE / "huggingface"),
                "TORCH_EXTENSIONS_DIR": str(CACHE / "torch_extensions"),
                "CUPY_CACHE_DIR": str(CACHE / "cupy_cache"), "MAX_JOBS": "4",
                "TORCH_CUDA_ARCH_LIST": "8.9", "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    for name, value in defaults.items():
        os.environ.setdefault(name, value)


def verify_assets(source):
    verify_source(CACHE / "upstream" / "Depth-Anything-3", DA3_COMMIT)
    verify_source(CACHE / "upstream" / "MegaLoc", MEGALOC_COMMIT)
    for relative, expected in WEIGHTS.items():
        if file_hash(CACHE / "weights" / relative) != expected:
            raise ValueError(f"Pretrained weight checksum mismatch: {relative}")
    if file_hash(source / "models" / "depth_anything_v2_vits.pth") != MONO_SHA256:
        raise ValueError("Depth Anything V2 Small weight checksum mismatch.")
    for relative in ("weights/xfeat.pt", "weights/xfeat-lighterglue.pt"):
        if not (source / "submodules" / "xfeat" / relative).is_file():
            raise FileNotFoundError(f"Missing pinned XFeat asset: {relative}")
    vgg = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / "vgg16-397923af.pth"
    if not vgg.is_file() or not file_hash(vgg).startswith("397923af"):
        raise ValueError("The official VGG16 checkpoint for LPIPS is missing or corrupted.")


@contextmanager
def pinned_hub(source):
    """Preserve official model constructors, resolving mutable Hub names locally."""
    import huggingface_hub
    import torch
    original_load = torch.hub.load
    original_download = torch.hub.load_state_dict_from_url
    original_hf = huggingface_hub.hf_hub_download

    def load(repo, name, *args, **kwargs):
        directories = {"verlab/accelerated_features": source / "submodules" / "xfeat",
                       "gmberton/MegaLoc": CACHE / "upstream" / "MegaLoc"}
        if repo not in directories:
            raise ValueError(f"An unpinned Torch Hub repository was requested: {repo}")
        kwargs.pop("trust_repo", None)
        model = original_load(str(directories[repo]), name, *args, source="local", **kwargs)
        return compatible_megaloc(model) if repo == "gmberton/MegaLoc" else model

    def hf_download(repo_id, filename, *args, **kwargs):
        if repo_id == "gberton/MegaLoc":
            path = CACHE / "weights" / "MegaLoc" / filename
            if filename not in {"config.json", "model.safetensors"} or not path.is_file():
                raise FileNotFoundError(f"Missing pinned MegaLoc asset: {filename}")
            return str(path)
        return original_hf(repo_id, filename, *args, **kwargs)

    def state_dict(url, *args, **kwargs):
        local_weights = {
            f"https://github.com/verlab/accelerated_features/raw/main/weights/{name}": name
            for name in ("xfeat.pt", "xfeat-lighterglue.pt")
        }
        if url in local_weights:
            return torch.load(source / "submodules" / "xfeat" / "weights" / local_weights[url],
                              map_location=kwargs.get("map_location", "cpu"), weights_only=True)
        return original_download(url, *args, **kwargs)

    with patch.object(torch.hub, "load", load), patch.object(torch.hub, "load_state_dict_from_url", state_dict), \
            patch.object(huggingface_hub, "hf_hub_download", hf_download):
        yield


def worker_cli(model_file):
    """Run one private job. Public experiment entry points always schedule six."""
    parser = argparse.ArgumentParser(description="Internal model worker; use run_experiment.py.")
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.job.read_text(encoding="utf-8"))
    validate_recorded_selection(record, record["dataset"])
    model_file = Path(model_file).resolve()
    if file_hash(model_file) != record["adapter_sha256"]:
        raise ValueError("models.py changed after the paired configuration was frozen.")
    configure_environment()
    module = load_module(model_file, "part2_worker_models")
    source = verify_source(Path(record["upstream_dir"]), module.UPSTREAM_COMMIT, require_submodules=True)
    workspace = Path(record["artifact_dir"])
    workspace.mkdir(parents=True, exist_ok=False)
    try:
        import torch
        import torch.multiprocessing as mp
        if not torch.cuda.is_available():
            raise RuntimeError("A supported CUDA environment is required; no CPU substitute is used.")
        mp.set_start_method("spawn", force=True)
        seed_everything(record["seed"])
        if record.get("execution_kind") == "checkpoint_reevaluation":
            from evaluation import evaluate_checkpoint
            from storage import write_json
            result = evaluate_checkpoint(record, workspace)
            write_json(workspace / "result.json", result)
            return 0
        inputs = materialize_inputs(record, workspace / "input" / "images")
        # i3dgs receives RGB only; reference cameras belong to evaluation.
        calibration = None
        with upstream_context(source, module.IMPORT_PATHS):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model = module.build_model(copy.deepcopy(record["parameters"]), inputs, workspace, calibration)
            state = model.reconstruct(record["input_ids"], started, record["seed"])
            torch.cuda.synchronize()
            state["total_seconds"] = time.perf_counter() - started
            state["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30 if module.SINGLE_GPU_PROCESS else None
            evaluator = load_module(model_file.with_name("evaluation.py"), "part2_worker_evaluation")
            result = evaluator.evaluate_scene(model, state, record, workspace)
        from storage import write_json
        write_json(workspace / "result.json", result)
        return 0
    finally:
        # Upstream SLAM constructors may raise while a mapping process is alive.
        # Do not leave it running after a failed scene or keyboard interruption.
        if "torch.multiprocessing" in sys.modules:
            for child in sys.modules["torch.multiprocessing"].active_children():
                child.terminate()
                child.join(timeout=5)


def implementation_hash(model_dir=PART2):
    """Hash execution code, excluding only the separately frozen entry settings."""
    import ast
    root = Path(model_dir)
    if root.name == "methods":
        root = root.parent
    records = {}
    for path in sorted([*root.glob("*.py"), *(root / "methods").glob("*.py")]):
        if path.name == "run_experiment.py":
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body if not (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "EXPERIMENT" for target in node.targets))]
            records[path.name] = object_hash(ast.dump(tree, include_attributes=False))
        else:
            records[str(path.relative_to(root))] = file_hash(path)
    return object_hash(records)


def run_worker(record, request, timeout):
    """One fresh GPU process per scene; terminate only its own process group."""
    from storage import write_json
    request = Path(request)
    if request.exists():
        if json.loads(request.read_text()) != record:
            raise ValueError("An existing worker request differs from the frozen run.")
    else:
        write_json(request, record)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(record["gpu"]),
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(record["seed"]),
                   "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "OPENBLAS_NUM_THREADS": "4", "WANDB_MODE": "disabled"}
    with request.with_suffix(".log").open("a", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-B", str(PART2 / "models.py"), "--job", str(request)],
                                   env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            process.wait(timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"Worker failed with code {process.returncode}; see {request.with_suffix('.log')}")
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    return json.loads((Path(record["artifact_dir"]) / "result.json").read_text())


def plan_experiment(experiment, args):
    """Read-only six-job planning, including checkpoint provenance when requested."""
    from config import experiment_parameters, resolve_configuration, PRESET_VERSION, UPSTREAM_COMMIT
    from dataset import SCENES, read_split
    from cameras import load_references
    from evaluation import EVALUATION_ID
    import storage
    artifact_root = args.artifact_root.resolve()
    if artifact_root.is_relative_to(PART2):
        raise ValueError("Heavyweight artifacts must remain outside Part2.")
    upstream = verify_source(args.upstream_dir.resolve(), UPSTREAM_COMMIT)
    settings = experiment["execution"]
    source_run = settings["source_run"]
    number = source_run if settings["resume"] else args.round or storage.next_experiment(artifact_root)
    if settings["resume"] and args.round not in (None, number):
        raise ValueError("A resume must use the source run ID.")
    root = PART2 / "output" / str(number)
    artifact_dir = artifact_root / "i3dgs" / str(number)
    if not settings["resume"] and (root.exists() or artifact_dir.exists()):
        raise FileExistsError(f"Run {number} already exists. Nothing was overwritten.")
    splits = {scene: read_split(PART2 / "splits" / f"{scene}.json", scene,
                               evaluation_split=experiment["evaluation_split"],
                               sparse_selection="uniform", full_selection="all") for scene in SCENES}
    configuration = (resolve_configuration(upstream, experiment_parameters(experiment))
                     if settings["mode"] == "train_evaluate" else None)
    code_hash = implementation_hash()
    source_snapshot = None
    sources = {}
    if settings["mode"] == "evaluate_only":
        for setting in storage.SETTINGS:
            rows, _, meta, snapshot = storage.load_run(PART2, setting, source_run)
            if source_snapshot is not None and source_snapshot != snapshot:
                raise ValueError("Source Full/Sparse model parameters differ.")
            source_snapshot = snapshot
            for scene, split in splits.items():
                request_path = artifact_root / "i3dgs" / str(source_run) / f"{setting}__{scene}.json"
                record = json.loads(request_path.read_text())
                if record.get("reevaluation") or record.get("checkpoint_source"):
                    raise ValueError("Select an original training run, not a chained re-evaluation.")
                if (record["input_ids"] != split[f"{setting}_train_ids"]
                        or record["parameters"] != snapshot["model_parameters"]
                        or record["seed"] != snapshot["seed"]
                        or record["implementation_sha256"] != meta[scene]["implementation_sha256"]):
                    raise ValueError("Source request differs from the published training configuration.")
                for key in ("dataset_sha256", "partition_sha256", "selection_protocol_id"):
                    if record[key] != split[key]:
                        raise ValueError(f"Source training protocol differs: {scene}/{key}")
                work = Path(record["artifact_dir"])
                audit_path, result_path = work / "evaluation.json", work / "result.json"
                audit, result = json.loads(audit_path.read_text()), json.loads(result_path.read_text())
                metrics = storage.validate_metrics(result["metrics"], len(record["input_ids"]))
                if any(rows[scene][key] != metrics[key] for key in storage.METRICS):
                    raise ValueError("Cached source scores differ from published metrics.")
                checkpoint = Path(audit["reconstruction_diagnostics"]["checkpoint"]).resolve()
                if not checkpoint.is_relative_to(work.resolve()):
                    raise ValueError("Checkpoint is outside the source workspace.")
                files = [request_path, audit_path, result_path, checkpoint / "hierarchy.ply",
                         checkpoint / "metadata.json", Path(record["reference_file"])]
                sources[(setting, scene)] = {"checkpoint": str(checkpoint), "evaluation": str(audit_path),
                    "result": str(result_path), "sha256": {str(path): file_hash(path) for path in files},
                    "source_round": source_run, "original_implementation_sha256": record["implementation_sha256"]}
        configuration = copy.deepcopy(source_snapshot["model_parameters"])
    frozen_experiment = copy.deepcopy(experiment)
    # Resume/plot switches are execution instructions, not scientific identity.
    frozen_experiment.pop("plotting")
    frozen_experiment["execution"].update(resume=False, dry_run=False)
    if settings["resume"]:
        frozen_experiment["execution"]["source_run"] = None
    snapshot = {"seed": experiment["seed"], "model_parameters": configuration,
                "experiment": frozen_experiment, "preset_version": PRESET_VERSION,
                "implementation_sha256": code_hash, "layout_version": "single-i3dgs-v1"}
    if source_snapshot:
        snapshot["parameter_source"] = {"run": source_run, "parameters_sha256": object_hash(source_snapshot)}
        snapshot["experiment"]["preset"] = "inherited_from_source"
        snapshot["experiment"]["parameter_overrides"] = {}
        for section in ("initialization", "keyframe_supplement", "nonkeyframe_replay"):
            snapshot["experiment"][section] = {"inherited_from_source": source_run}
    jobs = []
    for setting in storage.SETTINGS:
        for scene, split in splits.items():
            reference_file = (args.reference_dir / f"{scene}.json").resolve()
            load_references(reference_file, scene, split["full_train_ids"] + split["eval_ids"], split=split)
            record = {**split, "model": "i3dgs", "dataset": scene, "setting": setting, "round": number,
                "seed": experiment["seed"], "parameters": configuration,
                "input_ids": split[f"{setting}_train_ids"], "rgb_dir": str(SCENES[scene]),
                "evaluation_id": EVALUATION_ID, "reference_file": str(reference_file),
                "reference_sha256": file_hash(reference_file), "implementation_sha256": code_hash,
                "adapter_sha256": file_hash(PART2 / "models.py"), "upstream_dir": str(upstream),
                "artifact_dir": str(artifact_dir / setting / scene), "gpu": experiment["gpu"],
                "save_all_renders": experiment["saving"]["all_rendered_images"]}
            if sources:
                record["execution_kind"] = "checkpoint_reevaluation"
                record["checkpoint_source"] = sources[(setting, scene)]
                record["reevaluation"] = {"execution_kind": "checkpoint_reevaluation",
                    "source_round": source_run, "checkpoint_reused_without_training": True,
                    "reconstruction_cost_fields": "Inherited from the source training run."}
            jobs.append(record)
    snapshot["data_protocol"] = {
        "evaluation_id": EVALUATION_ID, "sparse_selection": "uniform", "full_selection": "all",
        "datasets": {scene: {
            **{key: split[key] for key in ("full_train_ids", "sparse_train_ids", "eval_ids",
                                           "preview_image_id", "split_sha256", "dataset_sha256",
                                           "partition_sha256", "selection_protocol_id")},
            "reference_sha256": next(record["reference_sha256"] for record in jobs if record["dataset"] == scene),
        } for scene, split in splits.items()},
    }
    if settings["resume"]:
        if not root.is_dir() or not artifact_dir.is_dir():
            raise ValueError("The source run is missing; resume cannot create a new run.")
        saved = json.loads((root / "parameters.json").read_text())
        if saved != snapshot:
            raise ValueError("Resume parameters/code differ from the frozen run.")
        identity = json.loads((root / "diagnostics.json").read_text())
        if identity["plan_sha256"] != object_hash(jobs):
            raise ValueError("Resume data, reference cameras, device or paths differ from the frozen run.")
    summary = {"run": number, "mode": settings["mode"], "preset": snapshot["experiment"]["preset"],
               "evaluation_split": experiment["evaluation_split"], "seed": experiment["seed"],
               "training": settings["mode"] == "train_evaluate", "experiments_started": False,
               "gpu_runtime_tested": False, "writes": False,
               "datasets": {scene: {"full": len(s["full_train_ids"]), "sparse": len(s["sparse_train_ids"]),
                           "validation": len(s["val_ids"]), "test": len(s["test_ids"]),
                           "evaluated": len(s["eval_ids"])} for scene, s in splits.items()},
               "jobs": len(jobs), "effective_configuration": configuration,
               "output": str(root), "artifacts": str(artifact_dir)}
    return {"number": number, "root": root, "artifacts": artifact_dir, "jobs": jobs,
            "parameters": snapshot, "experiment": experiment, "summary": summary}


def execute_experiment(plan, timeout):
    """Execute every scene/setting, resuming only hash-identical completed jobs."""
    import fcntl
    import shutil
    import storage
    import models
    from dataset import read_split
    from plotting import plot_run
    root, artifacts, jobs = plan["root"], plan["artifacts"], plan["jobs"]
    experiment, snapshot = plan["experiment"], plan["parameters"]
    # This check occurs before any numbered public output is created.
    configure_environment()
    models.preflight(Path(jobs[0]["upstream_dir"]))
    locks = CACHE / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / "i3dgs-experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if experiment["execution"]["resume"]:
            state = json.loads((root / "diagnostics.json").read_text())
        else:
            if root.exists() or artifacts.exists():
                raise FileExistsError("Run ID was reserved by another process.")
            artifacts.mkdir(parents=True, exist_ok=False)
            root.mkdir(parents=True, exist_ok=False)
            for setting in storage.SETTINGS:
                (root / setting).mkdir()
            storage.write_json(root / "parameters.json", snapshot)
            state = {"complete": False, "plan_sha256": object_hash(jobs), "jobs": {}, "failures": {}}
            storage.write_json(root / "diagnostics.json", state)
        for record in jobs:
            scene, setting = record["dataset"], record["setting"]
            key = f"{setting}/{scene}"
            try:
                if implementation_hash() != snapshot["implementation_sha256"]:
                    raise RuntimeError("Execution code changed after the run was frozen.")
                current = read_split(PART2 / "splits" / f"{scene}.json", scene,
                                     evaluation_split=experiment["evaluation_split"])
                if any(record.get(name) != value for name, value in current.items()):
                    raise RuntimeError("Frozen dataset contents changed.")
                if file_hash(Path(record["reference_file"])) != record["reference_sha256"]:
                    raise RuntimeError("Reference cameras changed.")
                workspace = Path(record["artifact_dir"])
                if key in state["jobs"]:
                    item = state["jobs"][key]
                    if item["request_sha256"] != object_hash(record) or any(
                        file_hash(workspace / name) != digest for name, digest in item["artifact_sha256"].items()):
                        raise ValueError("A completed job changed; it cannot be reused.")
                    storage.append_log(root, f"Reusing completed job {key}.")
                    continue
                storage.append_log(root, f"Starting run {plan['number']}: {key}.")
                request = artifacts / f"{setting}__{scene}.json"
                if (workspace / "result.json").exists():
                    if not request.exists() or json.loads(request.read_text()) != record:
                        raise ValueError("Completed cached worker has no matching request.")
                    result = json.loads((workspace / "result.json").read_text())
                else:
                    if workspace.exists():
                        failed = artifacts / "failed_attempts"
                        failed.mkdir(exist_ok=True)
                        target = failed / f"{setting}__{scene}__{time.time_ns()}"
                        workspace.rename(target)
                        storage.append_log(root, f"Preserved failed worker files at {target}.")
                    result = run_worker(record, request, timeout)
                state["jobs"][key] = storage.publish_scene(result, record, root, snapshot,
                                                           diagnostics=experiment["saving"]["diagnostics"])
                state["failures"].pop(key, None)
            except KeyboardInterrupt:
                storage.append_log(root, "Interrupted; the run remains incomplete and resumable.")
                return 130
            except Exception as error:
                state["failures"][key] = f"{type(error).__name__}: {error}"
                storage.append_log(root, f"Failed {key}: {state['failures'][key]}")
            finally:
                storage.save_run_tables(root, state["jobs"])
                storage.write_json(root / "diagnostics.json", state, replace=True)
        if state["failures"] or len(state["jobs"]) != 6:
            storage.append_log(root, "Incomplete run: no paired comparison was published.")
            return 1
        if implementation_hash() != snapshot["implementation_sha256"]:
            raise RuntimeError("Execution code changed before final comparison.")
        storage.save_comparison(plan["number"])
        state["complete"] = True
        storage.write_json(root / "diagnostics.json", state, replace=True)
        plot_run(plan["number"], experiment["plotting"])
        if not experiment["saving"]["checkpoints"] and experiment["execution"]["mode"] == "train_evaluate":
            # Delete only model directories owned by this successfully finished run.
            for record in jobs:
                workspace = Path(record["artifact_dir"]).resolve()
                target = workspace / "model"
                if target.is_symlink() or not target.resolve().is_relative_to(artifacts.resolve()):
                    raise ValueError("Refusing to remove a checkpoint outside this run.")
                if target.is_dir():
                    shutil.rmtree(target)
            storage.append_log(root, "Removed this run's model checkpoints as requested; metrics and renders remain.")
        storage.append_log(root, f"Completed run {plan['number']}: all three datasets, Full and Sparse.")
        return 0
