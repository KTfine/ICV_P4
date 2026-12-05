"""BRPO Equation 9 weights using official MASt3R descriptors and mutual matches.

Matching runs on a declared descriptor grid. Each accepted grid cell covers its
nearest-neighbor pixel footprint. This resolution choice and the epipolar
threshold are implementation details, not a claim of released BRPO code reuse.
"""
from Part1.Tools.configs.paths import PRETRAINED
import gc
import sys
import numpy as np
from Part3.Tools.configs.settings import CACHE, ASSETS
from Part3.Tools.models.geometry import fundamental_matrix, symmetric_epipolar_error

class BRPOConfidence:
    def __init__(self, config):
        self.config = config
        sys.path.insert(0, str(CACHE / "upstream/mast3r"))
        # CroCo's official imports use the generic top-level name "models",
        # also used by Part 2. Isolate that import without modifying either source.
        part2_models = sys.modules.pop("models", None)
        previous_path = sys.path.copy()
        sys.path.insert(0, str(CACHE / "upstream/mast3r/dust3r/croco"))
        import types
        import importlib.machinery
        croco_models = types.ModuleType("models")
        croco_models.__path__ = [str(CACHE / "upstream/mast3r/dust3r/croco/models")]
        croco_models.__spec__ = importlib.machinery.ModuleSpec("models", loader=None, is_package=True)
        sys.modules["models"] = croco_models
        try:
            from mast3r.model import AsymmetricMASt3R
            self.model = AsymmetricMASt3R.from_pretrained(str(PRETRAINED / "MASt3R")).cuda().eval()
        finally:
            sys.path[:] = previous_path
            if part2_models is not None:
                sys.modules["models"] = part2_models
        self.model.requires_grad_(False)

    def support(self, image, camera, reference):
        import torch
        import torch.nn.functional as F
        import cv2
        from mast3r.fast_nn import bruteforce_reciprocal_nns
        h, w = image.shape[:2]
        scale = self.config["matcher_resolution"] / max(h, w)
        mh, mw = max(16, round(h * scale / 16) * 16), max(16, round(w * scale / 16) * 16)
        def view(value, index):
            value = np.asarray(value).copy()
            if value.dtype == np.uint8:
                value = value.astype(np.float32) / 255
            tensor = torch.from_numpy(value).float().cuda().permute(2, 0, 1)[None]
            tensor = F.interpolate(tensor, size=(mh, mw), mode="bilinear", align_corners=False) * 2 - 1
            return {"img": tensor, "true_shape": torch.tensor([[mh, mw]], dtype=torch.int32),
                    "idx": index, "instance": str(index)}
        with torch.no_grad():
            first, second = self.model(view(image, 0), view(reference["image"], 1))
            stride = self.config["descriptor_stride"]
            offset = stride // 2
            desc_a = first["desc"][0, offset::stride, offset::stride].contiguous()
            desc_b = second["desc"][0, offset::stride, offset::stride].contiguous()
            gh, gw, channels = desc_a.shape
            nn_a, nn_b = bruteforce_reciprocal_nns(desc_a.reshape(-1, channels), desc_b.reshape(-1, channels),
                                                   device="cuda", block_size=4096, dist="dot")
        ia = np.flatnonzero(nn_b[nn_a] == np.arange(len(nn_a)))
        ib = nn_a[ia]
        xy_a = np.c_[ia % gw * stride + offset, ia // gw * stride + offset].astype(float)
        xy_b = np.c_[ib % gw * stride + offset, ib // gw * stride + offset].astype(float)
        border = self.config["border_px"]
        inside = ((xy_a >= border).all(1) & (xy_b >= border).all(1)
                  & (xy_a[:, 0] < mw - border) & (xy_a[:, 1] < mh - border)
                  & (xy_b[:, 0] < mw - border) & (xy_b[:, 1] < mh - border))
        def resized_camera(original):
            result = dict(original)
            K = original["K"].copy()
            K[0] *= mw / w
            K[1] *= mh / h
            result["K"] = K
            return result
        matrix = fundamental_matrix(resized_camera(camera), resized_camera(reference))
        if np.linalg.norm(matrix) < 1e-10:
            raise ValueError("Degenerate reference baseline for geometric confidence verification.")
        errors = symmetric_epipolar_error(xy_a, xy_b, matrix)
        accepted = inside & (errors <= self.config["epipolar_error_px"])
        grid = np.zeros((gh, gw), dtype=np.uint8)
        grid.reshape(-1)[ia[accepted]] = 1
        support = cv2.resize(grid, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return support, {"mutual_matches": int(len(ia)), "geometric_matches": int(accepted.sum()),
                         "supported_fraction": float(support.mean()), "matcher_size": [mw, mh],
                         "descriptor_grid": [gw, gh]}

    def mask(self, image, target, references, fusion_valid):
        first, audit_a = self.support(image, target, references[0])
        second, audit_b = self.support(image, target, references[1])
        weight = 0.5 * (first.astype(np.float32) + second.astype(np.float32))
        weight *= fusion_valid
        valid_fraction = float((weight > 0).mean())
        return weight, {"reference_a": audit_a, "reference_b": audit_b,
                        "valid_fraction": valid_fraction, "both_fraction": float((weight == 1).mean()),
                        "single_fraction": float((weight == 0.5).mean()),
                        "accepted": valid_fraction >= self.config["min_valid_fraction"]}

    def close(self):
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
