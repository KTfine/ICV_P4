"""ArtiFixer context generation, conservative mixing and unchanged HAD gates."""
import gc
import hashlib
import json
import os
import subprocess
import sys
import fcntl
import numpy as np
from Part3.Tools.configs.settings import ASSETS, ROOT, CACHE
from Part1.Tools.configs.paths import PRETRAINED, environment_python
from pathlib import Path
from functools import lru_cache
from Part3.Tools.records.storage import write_json, read_json, digest


def assets():
    return {
        'python': str(environment_python('artifixer')),
        'source': os.environ.get('CV_ARTIFIXER_SOURCE', str(CACHE/'upstream/ArtiFixer')),
        'camera_source': os.environ.get('CV_ARTIFIXER_CAMERA_SOURCE', str(CACHE/'upstream/ArtiFixer_camera_deps')),
        'base_model': str(PRETRAINED/'Wan2.1-T2V-1.3B-Diffusers'),
        'checkpoint': str(PRETRAINED/'ArtiFixer/artifixer-1.3b.pt'),
        'metric_weights': str(PRETRAINED/'DepthPro'),
        'pixel_area': 407040,
    }


@lru_cache(maxsize=1)
def assets_identity():
    """Invalidate teacher caches when weight bytes change; no path manifest needed."""
    cfg = assets()
    files = [Path(cfg['checkpoint']), Path(cfg['base_model'])/'vae/diffusion_pytorch_model.safetensors',
             Path(cfg['base_model'])/'vae/config.json', Path(cfg['base_model'])/'transformer/config.json']
    metric = Path(cfg['metric_weights'])
    if not metric.is_dir():
        raise FileNotFoundError(metric)
    files += sorted(p for p in metric.rglob('*') if p.is_file() and p.suffix in ('.json','.safetensors','.bin','.pt','.pth'))
    identity = {'settings':cfg, 'weights':{str(p.relative_to(PRETRAINED)):digest(p) for p in files}}
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def worker(request, log):
    cfg=assets()
    environment = {**os.environ, 'TORCH_EXTENSIONS_DIR':str(CACHE/'artifixer_extensions')}
    with log.open('w') as handle:
        subprocess.run([cfg['python'],'-I','-B',str(ROOT/'Tools/execution/temporal_worker.py'),str(request)],
                       env=environment,stdout=handle,stderr=subprocess.STDOUT,check=True)


def prepare_scale(model, views, source):
    from Part3.Tools.records.storage import save_image
    key=hashlib.sha256((json.dumps(source['source_hashes'],sort_keys=True)+digest(ROOT/'Tools/execution/temporal_worker.py')+
                        assets_identity()).encode()).hexdigest()
    root=ASSETS/'temporal_scale';root.mkdir(exist_ok=True)
    directory=root/key;directory.mkdir(exist_ok=True)
    receipt=directory/'scale.json'
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not receipt.exists():
            arrays={};records=[]
            for i,v in enumerate(views):
                depth,alpha=render_geometry(model,v)
                arrays[f'depth_{i}']=depth;arrays[f'alpha_{i}']=alpha
                image=directory/(v['id']+'.png');save_image(image,np.asarray(v['image']))
                records.append(dict(id=v['id'],image=str(image),fx=float(v['K'][0,0]),width=v['width']))
            np.savez_compressed(directory/'input.npz',**arrays)
            req=directory/'request.json'
            write_json(req,dict(mode='scale',assets=assets(),input=str(directory/'input.npz'),views=records,receipt=str(receipt)))
            worker(req,directory/'worker.log')
            write_json(directory/'identity.json',dict(r0=source['source_hashes'],training_ids=[v['id'] for v in views],
                       worker_sha256=digest(ROOT/'Tools/execution/temporal_worker.py'),assets_sha256=assets_identity()))
            (directory/'input.npz').unlink()
    return read_json(receipt)['camera_scale']


def generate(model, views, candidates, settings, directory, round_number, seed, camera_scale):
    """25 inference context frames; only original target IDs become supervision."""
    identity=dict(context=settings['context'],seed=seed,round=round_number,
                  views={v['id']:v['c2w'].tolist() for v in views})
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    locks=ASSETS/'temporal_outputs';locks.mkdir(exist_ok=True)
    # Component ablations can share identical R1 teacher outputs. Serialize their
    # cache writers so one worker cannot delete another worker's input file.
    with (locks/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _generate(model,views,candidates,settings,directory,round_number,seed,camera_scale)


def _generate(model, views, candidates, settings, directory, round_number, seed, camera_scale):
    import torch
    from Part3.Tools.models.geometry import interpolate_camera
    lookup={v['id']:v for v in views};groups={}
    for target,*_ in candidates:groups.setdefault(tuple(target['reference_ids']),[]).append(target)
    root=ASSETS/'temporal_outputs';root.mkdir(exist_ok=True)
    items=[];locations={};cached=[]
    for pair,targets in groups.items():
        a,b=[lookup[k] for k in pair]
        fractions=np.linspace(0,1,25)
        images=[];alphas=[];poses=[];unique={}
        for t in fractions:
            if float(t) not in unique:
                camera={**a,'c2w':interpolate_camera(a['c2w'],b['c2w'],float(t))}
                rgb,_=model.rgb_depth(camera);_,alpha=render_geometry(model,camera)
                unique[float(t)]=(np.clip(rgb*255,0,255).round().astype(np.uint8),alpha.astype(np.float16),camera['c2w'])
            rgb,alpha,pose=unique[float(t)];images.append(rgb);alphas.append(alpha);poses.append(pose)
        from Part3.Tools.models.geometry import reference_at_intrinsics
        b_shared = reference_at_intrinsics(b, a)
        arrays=dict(images=np.stack(images),alpha=np.stack(alphas),c2ws=np.stack(poses),K=a['K'],
                    references=np.stack([np.asarray(a['image']),np.asarray(b_shared['image'])]),reference_c2ws=np.stack([a['c2w'],b['c2w']]))
        indices=[int(round(t['fraction']*24)) for t in targets]
        if any(not np.allclose(poses[i],t['c2w'],atol=1e-5) for i,t in zip(indices,targets)):
            raise ValueError('Video output index does not match the fixed target camera.')
        item=dict(target_ids=[v['id'] for v in targets],reference_ids=list(pair),indices=indices,
                  context=settings['context'],camera_scale=camera_scale,
                  seed=seed+round_number*10000+int(hashlib.sha256('|'.join(pair).encode()).hexdigest()[:6],16))
        h=hashlib.sha256(json.dumps(item,sort_keys=True).encode()+assets_identity().encode()+
                        digest(ROOT/'Tools/execution/temporal_worker.py').encode())
        for k,v in sorted(arrays.items()):h.update(k.encode());h.update(v.tobytes())
        dest=root/h.hexdigest();dest.mkdir(exist_ok=True)
        item.update(input=str(dest/'input.npz'),output=str(dest/'output.npz'),receipt=str(dest/'receipt.json'))
        locations.update({v['id']:(dest,i) for i,v in enumerate(targets)})
        if (dest/'receipt.json').exists() and (dest/'output.npz').exists():cached.append(item)
        else:
            np.savez_compressed(dest/'input.npz',**arrays);items.append(item)
    if items:
        request=directory/'temporal_requests.json';receipt=directory/'temporal_worker.json'
        write_json(request,dict(mode='restore',assets=assets(),items=items,receipt=str(receipt)))
        gc.collect();torch.cuda.empty_cache();worker(request,directory/'temporal_worker.log')
        for item,audit in zip(items,read_json(receipt)):
            write_json(item['receipt'],{**audit,'output_sha256':digest(item['output'])})
            from pathlib import Path
            Path(item['input']).unlink()
    audits=[];result={}
    for item in cached+items:
        audit=read_json(item['receipt'])
        if digest(item['output'])!=audit['output_sha256']:raise ValueError('Temporal cache changed.')
        audits.append(audit)
    for target,(dest,index) in locations.items():result[target]=np.load(dest/'output.npz')['images'][index]
    write_json(directory/'temporal_audit.json',dict(policy=settings,pairs=audits,extra_training_targets=0,
        outputs=len(result),unique_clips=len(groups),cached_clips=len(cached),reference_ids=sorted({x for p in groups for x in p})))
    return result


def mix_and_score(restored, auxiliary, settings, config, directory, views):
    """Re-score the actual mixed target, retaining the baseline scoring references."""
    if not config['components']['had']:
        result=[]
        for camera,image,supported,references,target_dir,gate,render,a,b,sa,sb in restored:
            mixed=(1-settings['weight'])*image+settings['weight']*auxiliary[camera['id']]
            mixed=np.where(supported[...,None],mixed,render).astype(np.float32)
            result.append((camera,mixed,supported,references,target_dir,None,render,a,b,sa,sb))
        write_json(directory/'temporal_had_disabled.json',{'had':False,'fusion_weight':settings['weight']})
        return result
    import torch
    refs={v['id']:v for v in views}
    had={r['target_id']:r for r in read_json(directory/'had_audit.json')}
    requests=[];outputs=[]
    for item in restored:
        camera,image,supported,references,target_dir,gate,render,a,b,sa,sb=item
        mixed=((1-settings['weight'])*image+settings['weight']*auxiliary[camera['id']]).astype(np.float32)
        mixed=np.where(supported[...,None],mixed,render).astype(np.float32)
        d=target_dir/'temporal_had';d.mkdir(exist_ok=True)
        score_refs=[refs[k] for k in had[camera['id']]['scoring_reference_ids']]
        request=d/'input.npz'
        np.savez_compressed(request,ref_images=np.stack([np.asarray(v['image']) for v in score_refs]),
            ref_c2w=np.stack([v['c2w'] for v in score_refs]),ref_intrinsics=np.stack([v['K'] for v in score_refs]),
            target_c2w=camera['c2w'][None],target_intrinsics=camera['K'][None],
            hallucinated_images=mixed[None],pred_images=render[None])
        requests.append(str(request));outputs.append((camera,mixed,supported,references,target_dir,gate,render,a,b,sa,sb))
    path=directory/'temporal_had_requests.json';write_json(path,requests)
    env=os.environ.copy();env['PYTHONPATH']=str(ASSETS/'had_dependencies')+os.pathsep+env.get('PYTHONPATH','')
    gc.collect();torch.cuda.empty_cache()
    with (directory/'temporal_had.log').open('w') as log:
        subprocess.run([sys.executable,'-B','-m','Part3.Tools.models.components.had',str(path)],cwd=ROOT.parent,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    final=[]
    for item in outputs:
        camera,mixed,supported,references,target_dir,_,render,a,b,sa,sb=item
        score=np.load(target_dir/'temporal_had/had_confidence.npy')[0]
        gate=(score>config['method']['confidence_threshold']).astype(np.float32)
        np.save(target_dir/'selected_confidence.npy',score)
        (target_dir/'temporal_had/input.npz').unlink()
        final.append((camera,mixed,supported,references,target_dir,gate,render,a,b,sa,sb))
    return final


def render_geometry(model, camera):
    import torch
    from Part3.Tools.models.geometry import depth_features
    with torch.no_grad(), depth_features(model.scene):
        color=model.render_package(camera,regularize=False)['render']
        return (color[0]/color[1].clamp_min(1e-6)).cpu().numpy(),color[1].cpu().numpy()
