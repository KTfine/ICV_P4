"""Native i3dgs Gaussian continuation with fixed input cameras."""
from pathlib import Path
import copy
import time
import numpy as np
from Part3.Tools.data.dataset import part2_modules
from Part3.Tools.records.storage import write_json

class GaussianScene:

    def __init__(self, source, optimization, method=None, seed=None):
        import torch
        self.p2 = part2_modules()
        self.source, self.optimization = (source, copy.deepcopy(optimization))
        self.model = self.p2['models'].load_checkpoint(source['record']['parameters'], source['checkpoint'])
        self.scene = self.model.scene
        h = self.scene.hierarchy
        self.method = method or {'name': 'none'}
        self.initial_gaussians = h.active_gaussians_count
        if h.active_gaussians_count != h.cpu_nodes_count or (h.children >= 0).any():
            raise ValueError('This continuation adapter requires the original unmerged Sparse hierarchy.')
        self.scene.inference_mode = False
        h.inference_mode = False
        self.optimizer = None
        self.steps = 0
        self.seed = source['record']['seed'] if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        self.background_rng = torch.Generator(device='cuda').manual_seed(self.seed)
        self.regularization_rng = torch.Generator(device='cuda').manual_seed(self.seed + 700000)
        self.regularization_mask = None

    def begin_updates(self):
        import torch
        from scene.optimizers import SparseGaussianAdam
        h, args = (self.scene.hierarchy, self.scene.args)
        rates = {'xyz': args.position_lr, 'f_dc': args.feature_lr, 'f_rest': args.feature_lr / 20, 'scaling': args.scaling_lr, 'rotation': args.rotation_lr, 'opacity': args.opacity_lr}
        n = h.active_gaussians_count
        for key, item in h.active_gaussians.items():
            item['val'] = item['val'][:n].detach().clone()
            if key in rates:
                item['val'].requires_grad_(True)
                item['lr'] = rates[key] * self.optimization['lr_scale']
        h.active_gaussians_capacity = n
        self.optimizer = SparseGaussianAdam({k: h.active_gaussians[k] for k in h.PRIMITIVE_KEYS}, betas=(args.adam_beta1, args.adam_beta2))
        return {k: float(h.active_gaussians[k]['lr']) for k in rates}

    def apply_round(self, number):
        if number not in (1, 2):
            raise ValueError('The frozen continuation has exactly two rounds.')
        return self.optimization['steps_per_round']

    def render_package(self, camera, background=None, *, regularize=False):
        import torch
        from Part2.Tools.data.cameras import projection_matrix
        scene = self.scene
        names = ('f', 'tanfovx', 'tanfovy', 'projection_matrix')
        old = {name: getattr(scene, name) for name in names}
        width, height, K = (camera['width'], camera['height'], camera['K'])
        try:
            scene.f = torch.tensor(float(K[0, 0]), device='cuda', dtype=old['f'].dtype)
            scene.tanfovx, scene.tanfovy = (width / (2 * K[0, 0]), height / (2 * K[1, 1]))
            scene.projection_matrix = projection_matrix(K, width, height)
            w2c = np.linalg.inv(camera['c2w'])
            view_matrix = torch.tensor(w2c, dtype=torch.float32, device='cuda').T.contiguous()
            kwargs = {} if background is None else {'bg': background}
            from Part3.Tools.models.components.dropout import opacity_render
            with opacity_render(self, regularize):
                return scene.render(width, height, view_matrix, 1.0, **kwargs)
        finally:
            for name, value in old.items():
                setattr(scene, name, value)

    def render(self, w2c, intrinsics, width, height):
        return self.render_package({'c2w': np.linalg.inv(w2c), 'K': intrinsics, 'width': width, 'height': height})['render']

    def rgb_depth(self, camera):
        import torch
        with torch.no_grad():
            package = self.render_package(camera)
            rgb = package['render'].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            invdepth = package['invdepth'].squeeze().cpu().numpy()
            depth = np.divide(1.0, invdepth, out=np.zeros_like(invdepth), where=invdepth > 1e-07)
        return (rgb, depth)

    @staticmethod
    def loss(prediction, target, weight, dssim):
        from Part3.Tools.models.losses import reconstruction_loss
        return reconstruction_loss(prediction, target, weight, dssim)

    def optimize(self, real_views, pseudo_views, steps, *, control=False):
        """Two render/loss passes per update, replacing generated RGB by real RGB in the control."""
        import torch
        from Part3.Tools.models.components.dropout import sample
        if self.optimizer is None:
            self.begin_updates()
        def tensor(image):
            array=np.asarray(image).copy()
            value=torch.from_numpy(array).to('cuda',dtype=torch.float32)
            if array.dtype==np.uint8:value/=255
            return value.permute(2,0,1).contiguous()
        reals=[(v,tensor(v['image'])) for v in real_views]
        pseudos=[(v,tensor(v['image']),torch.from_numpy(v['mask']).float().cuda()) for v in pseudo_views]
        if not reals or (not pseudos and not control):
            raise RuntimeError('Required real/generated supervision is empty.')
        losses=[]
        torch.cuda.synchronize()
        started=time.perf_counter()
        for step in range(steps):
            self.regularization_mask=sample(self)
            self.optimizer.zero_grad()
            view,image=reals[int(self.rng.integers(len(reals)))]
            background=torch.rand(3,generator=self.background_rng,device='cuda')
            package=self.render_package(view,background,regularize=True)
            real_loss=self.loss(package['render'],image,None,self.scene.args.lambda_dssim)
            visibility=package['visibility_filter'].clone()
            if control:
                extra_view,extra_image=reals[int(self.rng.integers(len(reals)))];mask=None
            else:
                extra_view,extra_image,mask=pseudos[int(self.rng.integers(len(pseudos)))]
            extra=self.render_package(extra_view,background,regularize=True)
            coefficient=self.optimization['pseudo_weight']*extra_view.get('loss_scale',1.0)
            extra_loss=self.loss(extra['render'],extra_image,mask,self.scene.args.lambda_dssim)
            loss=real_loss+coefficient*extra_loss
            visibility |= extra['visibility_filter']
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite continuation loss.')
            loss.backward()
            self.optimizer.step(visibility,self.scene.hierarchy.active_gaussians_count)
            losses.append(float(loss.detach()));self.steps+=1
            if (step+1)%100==0:print(f'Update {step+1}/{steps}: loss={losses[-1]:.6f}',flush=True)
        torch.cuda.synchronize()
        return {'seconds':time.perf_counter()-started,'steps':steps,
                'first_loss':losses[0],'last_loss':losses[-1],'mean_loss':float(np.mean(losses)),
                'continuation_seed':self.seed,'effective_optimization':self.optimization,
                'regularization':self.method,'real_only':control,'render_passes':2*steps}

    def save(self, path):
        import torch
        from Part1.Tools.configs.paths import require_checkpoint_directory
        path = require_checkpoint_directory(path)
        path.mkdir(parents=True, exist_ok=True)
        h = self.scene.hierarchy
        with torch.no_grad():
            ids = h.id_in_hierarchy.cpu().long()
            for key in h.gaussian_nodes:
                h.gaussian_nodes[key]['val'][ids] = h.active_gaussians[key]['val'][:h.active_gaussians_count].detach().cpu()
            from Part3.Tools.models.components.dropout import inference_factor
            factor = inference_factor(self)
            raw = h.active_gaussians['opacity']['val']
            try:
                if factor != 1.0:
                    h.active_gaussians['opacity']['val'] = torch.logit((raw.sigmoid() * factor).clamp(1e-07, 1 - 1e-07))
                h.save_ply(str(path / 'hierarchy.ply'))
            finally:
                h.active_gaussians['opacity']['val'] = raw
        write_json(path / 'metadata.json', self.source['metadata'])
