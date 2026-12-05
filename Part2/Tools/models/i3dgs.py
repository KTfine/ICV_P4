"""Official i3dgs construction, training hooks and checkpoint rendering."""
from __future__ import annotations

import copy
from pathlib import Path
import time
import math
from types import SimpleNamespace

from Part2.Tools.execution.runtime import (
    configure_environment,
    configure_variable_bootstrap,
    pinned_hub,
    verify_assets,
    worker_cli,
)
from Part2.Tools.data.cameras import projection_matrix
from Part2.Tools.configs.settings import UPSTREAM_COMMIT
from Part1.Tools.configs.paths import PRETRAINED, require_checkpoint_directory, i3dgs_checkpoint


MODEL_NAME = "i3dgs"
SOURCE = "https://github.com/graphdeco-inria/i3dgs"

def preflight(source):
    """Fail before reserving a numbered round when the pinned runtime is incomplete."""
    configure_environment()
    import torch
    verify_assets(source)
    if torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8":
        raise RuntimeError("This baseline requires the pinned PyTorch 2.7.1 CUDA 12.8 environment.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    import cupy
    import diff_gaussian_rasterization
    import fused_ssim
    from simple_knn import _C
    # Importing PyTorch first loads the environment's CUDA 12 runtime libraries.
    if float(cupy.arange(4, dtype=cupy.float32).sum()) != 6.0:
        raise RuntimeError("The CuPy CUDA JIT preflight failed.")


class I3DGSModel:
    def __init__(self, configuration, images, workspace, *, checkpoint_dir):
        from Part2.Tools.execution.runtime import CACHE
        self.source = Path.cwd()
        verify_assets(self.source)
        from train import ReconstructionTask
        values = copy.deepcopy(configuration["upstream"])
        values.update(source_path=str(images.parent), images_dir="images", model_path=str(require_checkpoint_directory(checkpoint_dir)))
        values["da3_model_dir"] = str(PRETRAINED / "DA3-BASE")
        if values["test_hold"] != -1 or values["use_colmap_poses"] or values["eval_poses"] or values["shuffle"]:
            raise ValueError("i3dgs must use only ordered training RGBs, without COLMAP poses or test_hold.")
        self.task = ReconstructionTask(SimpleNamespace(**values))
        configure_variable_bootstrap(self.task)
        self.initialization_seconds = None
        self.displacement_floor = configuration["adapter"]["min_displacement_floor_px"]
        self.bootstrap_completed_at = None
        self.bootstrap_input_count = None
        self.bootstrap_selected_ids = None
        self.configuration, self.workspace = configuration, workspace

    def reconstruct(self, image_ids, started, seed):
        import torch
        dataset = self.task.dataset
        requested_names = [f"{image_id}.png" for image_id in image_ids]
        if set(requested_names) != set(dataset.image_name_list):
            raise ValueError("Recorded input order does not match the RGB-only image directory.")
        if requested_names != dataset.image_name_list:
            # The official loader sorts filenames and preloads immediately.
            # Finish its initial RGB futures before applying the frozen ID order.
            while not dataset.preload_queue.empty():
                dataset.preload_queue.get().result()
            paths = dict(zip(dataset.image_name_list, dataset.image_paths))
            dataset.image_paths = [paths[name] for name in requested_names]
            if dataset.mask_dir:
                masks = dict(zip(dataset.image_name_list, dataset.mask_paths))
                dataset.mask_paths = [masks[name] for name in requested_names]
            dataset.image_name_list = requested_names
            dataset.infos = {name: dataset.infos[name] for name in requested_names}
            dataset.current_index = 0
            dataset.start_preloading()
        from Part2.Tools.records.storage import write_json
        write_json(self.workspace / "input_order.json", {"image_ids": list(image_ids),
                   "loader_image_names": list(dataset.image_name_list), "camera_values_supplied": False})
        original_bootstrap = self.task._process_bootstrap_frame
        original_init_state = self.task._init_reconstruction_state

        def seeded_init_state():
            result = original_init_state()
            # Upstream creates this independent generator with seed 0; global
            # torch.manual_seed does not configure it. Seed before any GS step.
            self.task.scene_model.gs_rng.manual_seed(seed)
            # Preserve the official relative threshold, exposing only its
            # otherwise hard-coded 25-pixel floor for low-resolution inputs.
            self.task.min_displacement = max(
                self.displacement_floor,
                self.task.args.min_displacement * math.hypot(self.task.width, self.task.height),
            )
            if torch.initial_seed() != seed or torch.cuda.initial_seed() != seed:
                raise RuntimeError("The process/default CUDA RNG seed differs from the experiment seed.")
            return result

        def timed_bootstrap(*args, **kwargs):
            result = original_bootstrap(*args, **kwargs)
            if self.initialization_seconds is None and self.task._recon_bootstrap_keyframe_dicts is None:
                torch.cuda.synchronize()
                self.initialization_seconds = time.perf_counter() - started
                self.bootstrap_completed_at = Path(args[1]["name"]).stem
                self.bootstrap_input_count = int(args[4]) + 1
                self.bootstrap_selected_ids = [Path(keyframe.info["name"]).stem
                                               for keyframe in self.task.scene_model.keyframes]
            return result

        self.task._process_bootstrap_frame = timed_bootstrap
        self.task._init_reconstruction_state = seeded_init_state
        try:
            with pinned_hub(self.source):
                self.task.run()
        finally:
            self.task._process_bootstrap_frame = original_bootstrap
            self.task._init_reconstruction_state = original_init_state
            self.task.stop_viewer()
            self.task.dataset.executor.shutdown(wait=True, cancel_futures=True)
        self.scene = self.task.scene_model
        if self.scene is None or self.scene.n_active_gaussians <= 0 or self.initialization_seconds is None:
            raise RuntimeError("Official i3dgs did not bootstrap a nonempty Gaussian scene.")
        self.scene.enable_inference_mode()
        poses = {}
        for keyframe in self.scene.keyframes:
            image_id = Path(keyframe.info["name"]).stem
            if image_id not in image_ids:
                raise RuntimeError("An unexpected image entered the official reconstruction.")
            w2c = keyframe.get_Rt().detach()
            # Analytic SE(3) inversion preserves the exact homogeneous bottom
            # row; generic FP32 inversion can introduce spurious ~1e-8 terms.
            c2w = torch.eye(4, dtype=w2c.dtype, device=w2c.device)
            c2w[:3, :3] = w2c[:3, :3].T
            c2w[:3, 3] = -c2w[:3, :3] @ w2c[:3, 3]
            poses[image_id] = c2w.cpu().tolist()
        checkpoint = i3dgs_checkpoint(self.task.model_path, self.configuration)
        epochs = max(self.configuration['upstream']['save_at_finetune_epoch'], default=0)
        if not (checkpoint / "hierarchy.ply").is_file():
            raise RuntimeError("Official reconstruction did not save its durable hierarchy checkpoint.")
        identity = torch.eye(3, 4, device=self.scene.keyframes[0].colour_corr.device,
                             dtype=self.scene.keyframes[0].colour_corr.dtype)
        colour_deviation = torch.stack([
            (keyframe.colour_corr.detach() - identity).abs().max() for keyframe in self.scene.keyframes
        ]).max().item()
        if self.task.args.lr_colour_corr == 0 and colour_deviation != 0:
            raise RuntimeError("Disabled colour correction must remain exactly the identity.")
        diagnostics = {
            "process_torch_seed": int(torch.initial_seed()),
            "default_cuda_seed": int(torch.cuda.initial_seed()),
            "gaussian_sampling_seed": int(self.scene.gs_rng.initial_seed()),
            "bootstrap_completed_at": self.bootstrap_completed_at,
            "bootstrap_input_count": self.bootstrap_input_count,
            "bootstrap_selection": {
                "strategy": "native", "selected_ids": self.bootstrap_selected_ids,
                "selected_count": len(self.bootstrap_selected_ids),
            },
            "max_colour_correction_identity_deviation": colour_deviation,
            "effective_min_displacement_px": float(self.task.min_displacement),
            "final_shelved_frames": [
                {"image_id": Path(entry["info"]["name"]).stem, "reason": entry.get("reason", "unknown")}
                for entry in self.task._recon_shelf_dicts
            ],
            "official_keyframe_counters": dict(self.task._recon_kf_stats),
            "finetune_epochs": epochs,
            "native_finetune_budget": epochs * len(self.scene.keyframes),
            "finetune_steps": epochs * len(self.scene.keyframes),
            "checkpoint": str(checkpoint),
        }
        return {"poses_c2w": poses, "initialization_seconds": self.initialization_seconds,
                "reconstruction_diagnostics": diagnostics}

    def render(self, w2c, intrinsics, width, height):
        import torch
        scene = self.scene
        # Native i3dgs caches a centered square-pixel projection. Replace only
        # evaluation camera caches so unequal focal lengths/principal points are
        # not averaged or silently discarded. Gaussian/map parameters stay fixed.
        names = ("f", "tanfovx", "tanfovy", "projection_matrix")
        previous = {name: getattr(scene, name) for name in names}
        try:
            fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
            scene.f = torch.as_tensor(fx, dtype=previous["f"].dtype, device=previous["f"].device)
            scene.tanfovx, scene.tanfovy = width / (2 * fx), height / (2 * fy)
            scene.projection_matrix = projection_matrix(intrinsics, width, height)
            view = torch.as_tensor(w2c, dtype=torch.float32, device="cuda").T.contiguous()
            return scene.render(width, height, view, 1.0)["render"]
        finally:
            for name, value in previous.items():
                setattr(scene, name, value)


def build_model(configuration, images, workspace, *, checkpoint_dir):
    return I3DGSModel(configuration, images, workspace, checkpoint_dir=checkpoint_dir)


def load_checkpoint(configuration, checkpoint):
    """Load official inference state without initialization, training or pose fitting."""
    from scene.scene_model import SceneModel
    checkpoint = Path(checkpoint)
    if not (checkpoint / "hierarchy.ply").is_file() or not (checkpoint / "metadata.json").is_file():
        raise ValueError("A complete native checkpoint is required for re-evaluation.")
    model = I3DGSModel.__new__(I3DGSModel)
    model.scene = SceneModel.from_scene(str(checkpoint), SimpleNamespace(**configuration["upstream"]))
    return model


if __name__ == "__main__":
    raise SystemExit(worker_cli(__file__))
