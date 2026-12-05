"""Isolated frozen ArtiFixer inference and training-only metric scale calibration.

Camera conditioning follows the released ArtiFixer inference API. Only
generated context frames and registered Sparse training references enter it.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import time
import numpy as np


def scale(request):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor,DepthProForDepthEstimation
    cfg=request['assets'];data=np.load(request['input'])
    processor=AutoImageProcessor.from_pretrained(cfg['metric_weights'],local_files_only=True,use_fast=False)
    model,info=DepthProForDepthEstimation.from_pretrained(cfg['metric_weights'],local_files_only=True,
                    torch_dtype=torch.float16,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('DepthPro weights did not load exactly.')
    model=model.cuda().eval().requires_grad_(False);rows=[]
    with torch.inference_mode():
        for i,view in enumerate(request['views']):
            pixels=processor(images=Image.open(view['image']).convert('RGB'),return_tensors='pt')['pixel_values'].cuda().half()
            canonical=model(pixel_values=pixels).predicted_depth.float()
            depth=torch.from_numpy(data[f'depth_{i}']);alpha=torch.from_numpy(data[f'alpha_{i}'])
            canonical=F.interpolate(canonical[:,None],depth.shape,mode='bilinear',align_corners=False)[0,0].cpu()
            metric=(view['fx']/view['width'])/canonical.clamp_min(1e-6)
            valid=(alpha>.9)&(depth>1e-4)&torch.isfinite(metric)&(canonical>1e-5)&(metric<1000)
            if int(valid.sum())<100:raise ValueError('Insufficient training-only scale support.')
            ratio=metric[valid]/depth[valid]
            rows.append(dict(id=view['id'],pixels=int(valid.sum()),metric_scale=float(ratio.median())))
    factor=float(np.median([r['metric_scale'] for r in rows]))
    if not math.isfinite(factor) or factor<=0:raise ValueError('Invalid metric conditioning scale.')
    return dict(camera_scale=.01*factor,per_input=rows,heldout_used=False,reference_poses_used=False,
                used_as_gaussian_depth_supervision=False,rule='0.01 * median input metric-depth / R0 expected-depth ratio')


def load_teacher(cfg):
    import torch
    for path in (cfg['source'],cfg['camera_source']):sys.path.insert(0,path)
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLWan,WanTransformer3DModel
    from model_eval.checkpoint_loading import load_model_weights_from_pt
    from model_training.net.attention_config import configure_attention
    from model_training.pipeline.wan_kv_cache_pipeline import ArtifixerKvCachePipeline
    base=Path(cfg['base_model']);device=torch.device('cuda');dtype=torch.bfloat16
    vae=AutoencoderKLWan.from_pretrained(str(base),subfolder='vae',torch_dtype=dtype,local_files_only=True).to(device)
    with init_empty_weights(include_buffers=False):
        transformer=WanTransformer3DModel.from_config(json.loads((base/'transformer/config.json').read_text()))
        pipe=ArtifixerKvCachePipeline(vae,transformer,None,None,7,21,7,False,1,False,
                                    attention_backend=configure_attention(device),flow_shift=5.)
    load_model_weights_from_pt(pipe.transformer,cfg['checkpoint'],device=device,dtype=dtype)
    pipe.to(device=device,dtype=dtype).eval().requires_grad_(False)
    if any(p.is_meta for p in pipe.parameters()):raise ValueError('Unmaterialized teacher weights.')
    return pipe


def restore(pipe, item, cfg):
    import torch
    import torch.nn.functional as F
    from model_training.data.utils import compute_camera_conditioning
    data=np.load(item['input'])
    rgb=torch.from_numpy(data['images']).float().permute(0,3,1,2)/255
    alpha=torch.from_numpy(data['alpha']).float()
    refs=torch.from_numpy(data['references']).float().permute(0,3,1,2)/255
    _,_,H,W=rgb.shape
    scale=math.sqrt(cfg['pixel_area']/(H*W));h=max(16,int(H*scale/16)*16);w=max(16,int(W*scale/16)*16)
    resize=lambda x:F.interpolate(x,(h,w),mode='bilinear',align_corners=False)
    K=torch.from_numpy(data['K']).float();K[0]*=w/W;K[1]*=h/H
    # Convert integer-center intrinsics to the edge-coordinate convention used
    # by camera ray conditioning before normalizing by image dimensions.
    K[0,2]+=.5*w/W;K[1,2]+=.5*h/H
    row=torch.tensor([K[0,0]/w,K[1,1]/h,K[0,2]/w,K[1,2]/h,0.,0.,0.,0.])
    poses=torch.from_numpy(data['c2ws']).float();references=torch.from_numpy(data['reference_c2ws']).float()
    poses[:,:3,1:3]*=-1;references[:,:3,1:3]*=-1
    condition=compute_camera_conditioning({},poses,references,item['camera_scale'],h,w,skip_vae_check=True,
            target_intrinsics=row[None].expand(25,-1).clone(),neighbor_intrinsics=row[None].expand(len(refs),-1).clone(),pose_alignment='mean')
    def pad(x):return torch.cat([x,x[-1:].expand(7-len(x),*x.shape[1:])],0)
    inputs=dict(rendered_rgb=resize(rgb)[None],rendered_opacity=resize(alpha[:,None])[:,0].clamp(0,1)[None],neighbors=resize(refs)[None])
    for k,v in condition.items():inputs[k]=(pad(v) if k in ('camera_rays','w2cs','Ks') else v)[None]
    for k in ('rendered_opacity','camera_rays'):inputs[k]=inputs[k].to(torch.bfloat16)
    for k in ('neighbor_w2cs','neighbor_Ks'):inputs[k]=inputs[k].cuda()
    inputs['prompt']=torch.zeros(1,512,4096,device='cuda',dtype=torch.bfloat16)
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        video=pipe.forward_inference(**inputs,num_inference_steps=4,max_neighbors_per_encode=1,
                                    noise_seed=item['seed'],show_progress=False)
        if video.shape!=(1,25,3,h,w) or not torch.isfinite(video).all():raise ValueError('Invalid video restoration.')
        chosen=F.interpolate(video[0,item['indices']].float(),(H,W),mode='bilinear',align_corners=False).clamp(0,1)
    np.savez_compressed(item['output'],images=chosen.permute(0,2,3,1).cpu().numpy())
    return dict(target_ids=item['target_ids'],reference_ids=item['reference_ids'],context=item['context'],
        context_count=25,unique_context_poses=len(np.unique(data['c2ws'].reshape(25,-1),axis=0)),
        output_indices=item['indices'],camera_scale=item['camera_scale'],raster=[h,w],steps=4,
        seconds=time.perf_counter()-start,peak_vram_gb=torch.cuda.max_memory_allocated()/2**30,
        heldout_used=False,reference_poses_used=False)


def main():
    import torch
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser();parser.add_argument('request',type=Path);args=parser.parse_args()
    req=json.loads(args.request.read_text())
    if req['mode']=='scale':result=scale(req)
    else:
        pipe=load_teacher(req['assets']);result=[]
        for item in req['items']:
            result.append(restore(pipe,item,req['assets']));print('Restored',item['target_ids'],flush=True)
    Path(req['receipt']).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
