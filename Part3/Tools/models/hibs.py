"""Official HIBS training with the same tuned backbone and camera interface."""
import copy
from pathlib import Path
from unittest.mock import patch
from Part3.Tools.data.dataset import part2_modules
from Part3.Tools.records.storage import write_json
from Part3.Tools.configs.hibs import BACKBONE, HIBS_COMMIT, PPISP_COMMIT, EXPERIMENT


def configuration(record):
    from hibs.args import get_args, UPSTREAM_DEFAULTS
    official = vars(get_args(["-s", ".", "-m", "__MODEL_ARTIFACTS__"]))
    result = copy.deepcopy(record["parameters"])
    if "hibs_options" in record:
        raise ValueError("HIBS parameter tuning is not part of the paper protocol.")
    values = {**official, **result["upstream"], **UPSTREAM_DEFAULTS}
    if values["ppisp"]:
        values["lr_colour_corr"] = 0.0  # HibsTask enforces this official replacement.
    if values["freeze_beta"]:
        values.update(beta_lr=0.0, shape_confidence=False, beta_solidify=0.0)
    result["upstream"] = values
    result["hibs"] = {"commit": HIBS_COMMIT, "ppisp_commit": PPISP_COMMIT,
                      "component_defaults": {k: v for k, v in official.items()
                                             if k not in record["parameters"]["upstream"]},
                      "backbone_overrides_owned_by_hibs": UPSTREAM_DEFAULTS,
                      "test_appearance": EXPERIMENT["test_appearance"]}
    return result


def build(record, workspace):
    import train
    from hibs.task import HibsTask
    from hibs import patch as hibs_patch
    p2 = part2_modules()
    config = configuration(record)
    write_json(workspace / "parameters.json", config)
    hibs_patch.install()
    # Reuse the audited input-order, seed, native-keyframe and timing hooks.
    # HibsTask itself inherits the unmodified official ReconstructionTask.
    with patch.object(train, "ReconstructionTask", HibsTask):
        model = p2["models"].I3DGSModel(config, workspace / "input/images", workspace, checkpoint_dir=record["checkpoint_dir"])
    model.hibs_configuration = config
    return model


def camera_settings(scene, intrinsics, width, height):
    import faster_beta_splatting as fbs
    # OpenCV K describes integer pixel centers. The official beta rasterizer
    # samples index + 0.5, so convert K to that coordinate system exactly once.
    return fbs.RasterizerSettings(width=int(width), height=int(height),
        focal_x=float(intrinsics[0, 0]), focal_y=float(intrinsics[1, 1]),
        center_x=float(intrinsics[0, 2]) + 0.5, center_y=float(intrinsics[1, 2]) + 0.5,
        active_sh_bases=(scene.active_sh_degree if scene.active_sh_degree < 0
                         else (scene.active_sh_degree + 1) ** 2),
        near_plane=scene.args.render_near_plane, far_plane=scene.args.render_far_plane,
        invdepth=False, main_ids=False)


class HeldoutRenderer:
    """Exact reference K with official beta rendering and training-only PPISP."""
    def __init__(self, scene, record):
        self.scene = scene
        self._ids = iter(record["eval_ids"])
        self.appearance_audit = []
        self.training = sorted((Path(k.info["name"]).stem, k.index) for k in scene.keyframes)
        if not self.training or any(name not in record["input_ids"] for name, _ in self.training):
            raise ValueError("Exposure interpolation must use registered training frames only.")

    def _appearance(self, image, image_id):
        import torch
        from ppisp import ppisp_apply
        scene = self.scene
        before = [item for item in self.training if item[0] < image_id]
        after = [item for item in self.training if item[0] > image_id]
        neighbours = ([before[-1]] if before else []) + ([after[0]] if after else [])
        indices = [index for _, index in neighbours]
        exposure = scene.ppisp.exposure_params[indices].mean(dim=0, keepdim=True).contiguous()
        color = scene.ppisp.color_params[indices].mean(dim=0, keepdim=True).contiguous()
        # Same neighbour-mean rule as official harmonize_test_exposure, without
        # registering test images or adding them to the training dataset.
        height, width = image.shape[1:]
        corrected = ppisp_apply(exposure, scene.ppisp.vignetting_params, color,
                               scene.ppisp.crf_params, image.permute(1, 2, 0).contiguous(),
                               None, width, height, 0, 0)
        self.appearance_audit.append({"image_id": image_id, "training_neighbours": [n for n, _ in neighbours]})
        return corrected.permute(2, 0, 1).clamp(0, 1)

    def render(self, w2c, intrinsics, width, height):
        import torch
        import faster_beta_splatting as fbs
        image_id = next(self._ids)
        scene = self.scene
        matrix = torch.as_tensor(w2c, dtype=torch.float32, device="cuda")[:3].contiguous()
        center = (-(matrix[:3, :3].T @ matrix[:3, 3])).contiguous()
        scene.hierarchy.update_cut(center, scene.render_tau)
        with scene.lock:
            params = scene._prepare_render_params(False, 1.0)
            if params is None:
                raise RuntimeError("The official hierarchy returned no renderable beta primitives.")
            xyz, opacity, dc, rest, scale, rotation, beta = params
            settings = camera_settings(scene, intrinsics, width, height)
            image = fbs.rasterize_with_grads(matrix, center, xyz, scale, rotation, opacity,
                       beta, dc, scene._lobe_view(rest), torch.zeros(3, device="cuda"), settings)[0]
        return self._appearance(image, image_id) if scene.ppisp is not None else image
