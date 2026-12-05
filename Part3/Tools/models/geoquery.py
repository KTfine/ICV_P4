"""Frozen official GeoQuery image restoration adapter."""
from contextlib import ExitStack
from Part1.Tools.configs.paths import PRETRAINED
import gc
import sys
import numpy as np
from Part3.Tools.configs.settings import CACHE, ASSETS

class GeoQueryRefiner:

    def __init__(self, settings):
        import torch
        self.settings = settings
        root = CACHE / 'upstream/GeoQuery'
        sys.path.insert(0, str(root / 'src'))
        from model import GeoQuery
        from transformers import AutoTokenizer, CLIPTextModel
        from diffusers import AutoencoderKL, DDPMScheduler
        from geoquery_unet import UNet2DConditionModel
        from unittest.mock import patch
        with ExitStack() as stack:
            for cls in (AutoTokenizer, CLIPTextModel, AutoencoderKL, DDPMScheduler, UNet2DConditionModel):
                original = cls.from_pretrained

                def offline_load(identifier, *args, _original=original, **kwargs):
                    if str(identifier) == 'stabilityai/sd-turbo':
                        identifier = str(PRETRAINED / 'sd-turbo')
                    kwargs['local_files_only'] = True
                    return _original(identifier, *args, **kwargs)
                stack.enter_context(patch.object(cls, 'from_pretrained', offline_load))
            self.model = GeoQuery(pretrained_path=str(PRETRAINED / 'GeoQuery/geoquery_window_size3_down1.pkl'), timestep=settings['timestep'], neighborhood_size=settings['window_size'], low_res_only=settings['low_res_only'])
        self.model.set_eval()
        self.model.requires_grad_(False)

    def restore(self, render, reference, target, seed):
        import torch
        from PIL import Image
        from Part3.Tools.models.geometry import reference_at_intrinsics
        reference = reference_at_intrinsics(reference, target)
        image = Image.fromarray((np.clip(render, 0, 1) * 255).round().astype(np.uint8))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            with torch.no_grad():
                output, _ = self.model.sample(image, reference['image'], reference['depth'], target['K'], reference['c2w'], target['c2w'], prompt=self.settings['prompt'])
        return np.asarray(output, dtype=np.float32) / 255

    def close(self):
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
