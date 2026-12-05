"""Pinned assets, isolated GPU workers and experiment execution support."""
from __future__ import annotations

import argparse
import contextlib
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

from Part2.Tools.data.dataset import file_hash, validate_recorded_selection, materialize_inputs
from Part1.Tools.configs.paths import PRETRAINED, configure_pretrained

CACHE = Path(os.environ.get("CV_PROJECT_CACHE", Path.home() / ".cache" / "cv-project4"))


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
    configure_pretrained()
    cuda = os.environ.get('CV_CUDA128_HOME', str(CACHE / 'cuda-12.8'))
    defaults = {"CUDA_HOME": cuda, "CUDA_PATH": cuda,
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
        if file_hash(PRETRAINED / relative) != expected:
            raise ValueError(f"Pretrained weight checksum mismatch: {relative}")
    if file_hash(PRETRAINED / "Depth-Anything-V2" / "depth_anything_v2_vits.pth") != MONO_SHA256:
        raise ValueError("Depth Anything V2 Small weight checksum mismatch.")
    for relative in ("xfeat.pt", "xfeat-lighterglue.pt"):
        if not (PRETRAINED / "XFeat" / relative).is_file():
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
    original_torch_load = torch.load
    original_exists = os.path.exists
    redirected = {
        str((source / 'models/depth_anything_v2_vits.pth').resolve()): PRETRAINED / 'Depth-Anything-V2/depth_anything_v2_vits.pth',
        **{str((source / 'submodules/xfeat/weights' / name).resolve()): PRETRAINED / 'XFeat' / name
           for name in ('xfeat.pt', 'xfeat-lighterglue.pt')},
    }
    def local_path(path):
        return redirected.get(str(Path(path).resolve()), path) if isinstance(path, (str, os.PathLike)) else path
    def load_file(path, *args, **kwargs):
        return original_torch_load(local_path(path), *args, **kwargs)
    def exists(path):
        return original_exists(local_path(path))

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
            path = PRETRAINED / "MegaLoc" / filename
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
            return torch.load(PRETRAINED / "XFeat" / local_weights[url],
                              map_location=kwargs.get("map_location", "cpu"), weights_only=True)
        return original_download(url, *args, **kwargs)

    with patch.object(torch.hub, "load", load), patch.object(torch.hub, "load_state_dict_from_url", state_dict), \
            patch.object(huggingface_hub, "hf_hub_download", hf_download), \
            patch.object(torch, "load", load_file), patch.object(os.path, "exists", exists):
        yield


def worker_cli(model_file):
    """Run one private job; the coordinator pairs Full/Sparse for the declared scenes."""
    parser = argparse.ArgumentParser(description="Internal model worker; use run_experiment.py.")
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.job.read_text(encoding="utf-8"))
    validate_recorded_selection(record, record["dataset"])
    model_file = Path(model_file).resolve()
    if file_hash(model_file) != record["adapter_sha256"]:
        raise ValueError("The model adapter changed after the paired configuration was frozen.")
    configure_environment()
    module = __import__("Part2.Tools.models.i3dgs", fromlist=["models"])
    source = verify_source(Path(record["upstream_dir"]), module.UPSTREAM_COMMIT, require_submodules=True)
    workspace = Path(record["artifact_dir"])
    workspace.mkdir(parents=True, exist_ok=False)
    try:
        import torch
        import torch.multiprocessing as mp
        if not torch.cuda.is_available():
            raise RuntimeError("A supported CUDA environment is required; no CPU substitute is used.")
        module.preflight(source)
        mp.set_start_method("spawn", force=True)
        seed_everything(record["seed"])
        if record.get("execution_kind") == "checkpoint_reevaluation":
            from Part2.Tools.metrics.evaluation import evaluate_checkpoint
            from Part2.Tools.records.storage import write_json
            result = evaluate_checkpoint(record, workspace)
            write_json(workspace / "result.json", result)
            return 0
        inputs = materialize_inputs(record, workspace / "input" / "images")
        # i3dgs receives RGB only; reference cameras belong to evaluation.
        with upstream_context(source):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model = module.build_model(copy.deepcopy(record["parameters"]), inputs, workspace, checkpoint_dir=record["checkpoint_dir"])
            state = model.reconstruct(record["input_ids"], started, record["seed"])
            torch.cuda.synchronize()
            state["total_seconds"] = time.perf_counter() - started
            state["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
            from Part2.Tools.metrics import evaluation as evaluator
            result = evaluator.evaluate_scene(model, state, record, workspace)
        from Part2.Tools.records.storage import write_json
        write_json(workspace / "result.json", result)
        from Part2.Tools.records.checkpoints import save_receipt
        save_receipt(record, state, result)
        return 0
    finally:
        # Clean up any child process left by an interrupted native worker.
        # Do not leave it running after a failed scene or keyboard interruption.
        if "torch.multiprocessing" in sys.modules:
            for child in sys.modules["torch.multiprocessing"].active_children():
                child.terminate()
                child.join(timeout=5)
