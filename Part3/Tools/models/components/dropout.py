"""Opacity regularizers adapted from arXiv:2508.12720, Equations 4--6."""
from contextlib import contextmanager


def sample(owner):
    import torch
    method = owner.method
    if method['name'] not in ('gaussian_dropout', 'had_dropout'):
        return None
    h=owner.scene.hierarchy
    values = h.active_gaussians['opacity']['val'][:h.active_gaussians_count]
    return (torch.rand(values.shape, device=values.device, generator=owner.regularization_rng)
            >= method['probability']).to(values.dtype)


def inference_factor(owner):
    return 1 - owner.method['probability'] if owner.method['name'] in ('gaussian_dropout', 'had_dropout') and owner.steps > 0 else 1.0


@contextmanager
def opacity_render(owner, training):
    """Transform activated alpha while preserving gradients to native raw logits."""
    import torch
    multiplier = owner.regularization_mask if training else inference_factor(owner)
    if multiplier is None or isinstance(multiplier, float) and multiplier == 1.0:
        yield
        return
    original = owner.scene._render
    def render(xyz, opacity_raw, *args, **kwargs):
        alpha = (torch.sigmoid(opacity_raw) * multiplier).clamp(1e-7, 1 - 1e-7)
        return original(xyz, torch.logit(alpha), *args, **kwargs)
    owner.scene._render = render
    try:
        yield
    finally:
        owner.scene._render = original
