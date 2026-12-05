"""Unchanged RGB L1/DSSIM objective and confidence-weighted pixel reduction."""
def reconstruction_loss(prediction,target,weight,dssim):
    from fused_ssim import FusedSSIMMap
    l1=(prediction-target).abs().mean(0)
    ssim=FusedSSIMMap.apply(0.01**2,0.03**2,prediction[None].contiguous(),
                           target[None].contiguous(),'same',True,2)[0]
    error=(1-ssim).mean(0)
    value=(1-dssim)*l1+dssim*error
    return value.mean() if weight is None else (value*weight).sum()/weight.sum().clamp_min(1e-8)
