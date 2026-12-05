"""Download or verify the frozen model assets used by each Part."""
import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from Part1.Tools.configs.paths import PRETRAINED


def hf(repo, revision, filename, target, checksum=None, size=None, candidates=()):
    return {'path':target,'url':f'https://huggingface.co/{repo}/resolve/{revision}/{filename}',
            'sha256':checksum,'size':size,'candidates':list(candidates)}


def specifications(profile):
    from Part1.Tools.configs.assets import pretrained_assets
    fixed=[];bundles=[]
    if profile in ('part1','all'):
        fixed += [{'path':a['path'].removeprefix('Pretrained/'),'url':a['url'],
                   'sha256':a['sha256'],'size':a['size_bytes']} for a in pretrained_assets()]
    if profile in ('part2','part3','all'):
        for name,repo,revision,model_sha,config_sha,size in (
            ('DA3-BASE','depth-anything/DA3-BASE','f4a6c9b3c95e41c82048423d3493a81ec3fa810e',
             'e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5','5e34115ebc17bd2d8d43033c5f72e9446ac8833fd61d3fa160b7e67e0bb5b7b5',541518028),
            ('MegaLoc','gberton/MegaLoc','a0f34722c4297ff787e022433799250180860af7',
             'd4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8','299c9237996e9f70e0215581ae49413de332b7fe461cbefdb1903e1dcae367ff',914577436)):
            fixed += [hf(repo,revision,'model.safetensors',name+'/model.safetensors',model_sha,size),
                      hf(repo,revision,'config.json',name+'/config.json',config_sha)]
        fixed.append(hf('depth-anything/Depth-Anything-V2-Small','main','depth_anything_v2_vits.pth',
            'Depth-Anything-V2/depth_anything_v2_vits.pth',
            '715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378',99218434,
            ('upstream/i3dgs/models/depth_anything_v2_vits.pth',)))
        for filename,sha in (
            ('xfeat.pt','0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b'),
            ('xfeat-lighterglue.pt','766102df37f11189efe5b0811d1f47c72b22629b79bfabfcfff9d2a2f84654b8')):
            fixed.append({'path':'XFeat/'+filename,'url':'https://raw.githubusercontent.com/verlab/accelerated_features/main/weights/'+filename,
                'sha256':sha,'candidates':['upstream/i3dgs/submodules/xfeat/weights/'+filename]})
        vgg=next(a for a in pretrained_assets() if a['repo']=='torchvision/VGG16')
        fixed.append({'path':vgg['path'].removeprefix('Pretrained/'),'url':vgg['url'],'sha256':vgg['sha256'],
            'size':vgg['size_bytes'],'candidates':['torch/hub/checkpoints/'+vgg['file'],'part1-runtime/cache/torch/hub/checkpoints/'+vgg['file']]})
    if profile in ('part3','all'):
        fixed.append(hf('DIG-UESTC/GeoQuery','78862f07c9711f6b384215073838a90be457365e',
            'geoquery_window_size3_down1.pkl','GeoQuery/geoquery_window_size3_down1.pkl',
            '3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1',5227917490))
        fixed.append({'path':'HAD/ckpt_0000000000010000.pt',
            'url':'https://drive.usercontent.google.com/download?id=1004LRTsUr0k1D42Ivcg2Q2Zbzjx2mVCg&export=download&confirm=t',
            'sha256':'dd272986eaded1eee8058af4cc619ec94c0dab320942e2549db6d1ea84a2acce','size':783659143})
        bundles += [
            ('MASt3R','naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric','06e7259f34c3060f322df5cb0c7b9094f57e41fc',
             ('config.json','model.safetensors')),
            ('sd-turbo','stabilityai/sd-turbo','b261bac6fd2cf515557d5d0707481eafa0485ec2',
             ('model_index.json','scheduler/*.json','tokenizer/*','text_encoder/config.json','text_encoder/model.safetensors',
              'unet/config.json','unet/diffusion_pytorch_model.safetensors','vae/config.json','vae/diffusion_pytorch_model.safetensors'))]
    if profile in ('artifixer','part3','all'):
        fixed.append(hf('nvidia/ArtiFixer','4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc','artifixer-1.3b.pt',
            'ArtiFixer/artifixer-1.3b.pt','23e909fb4232c6a74a1c59eaf0ebfd419dd188e601aa0ab0145b9aaea821e059',6715346651))
        bundles += [
            ('Wan2.1-T2V-1.3B-Diffusers','Wan-AI/Wan2.1-T2V-1.3B-Diffusers','0fad780a534b6463e45facd96134c9f345acfa5b',
             ('model_index.json','transformer/config.json','vae/config.json','vae/diffusion_pytorch_model.safetensors')),
            ('DepthPro','apple/DepthPro-hf','de816c8ce7168afcb231f96d501d72b869d0beda',
             ('config.json','preprocessor_config.json','model.safetensors'))]
    return list({a['path']:a for a in fixed}.values()),bundles


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        result=super().redirect_request(req,fp,code,msg,headers,newurl)
        if result is not None and urllib.parse.urlparse(req.full_url).hostname!=urllib.parse.urlparse(newurl).hostname:
            result.remove_header('Authorization')
        return result


def open_url(opener,url,headers=None):
    headers=dict(headers or {})
    if urllib.parse.urlparse(url).hostname=='huggingface.co' and os.environ.get('HF_TOKEN'):
        headers['Authorization']='Bearer '+os.environ['HF_TOKEN']
    return opener.open(urllib.request.Request(url,headers=headers),timeout=60)


def digest(path,kind='sha256'):
    result=hashlib.new(kind)
    if kind=='sha1':result.update(b'blob '+str(path.stat().st_size).encode()+b'\0')
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def verify(path,item):
    if not path.is_file() or path.is_symlink():raise ValueError(f'Missing independent model file: {path}')
    if item.get('size') is not None and path.stat().st_size!=item['size']:raise ValueError(f'Incorrect file size: {path}')
    if item.get('sha256') and digest(path)!=item['sha256']:raise ValueError(f'Incorrect SHA-256: {path}')
    if item.get('git_sha1') and digest(path,'sha1')!=item['git_sha1']:raise ValueError(f'Incorrect Git blob hash: {path}')


def resolve_bundle(bundle,opener):
    name,repo,revision,patterns=bundle
    with open_url(opener,f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true') as response:
        info=json.load(response)
    if info['sha']!=revision:raise ValueError('Model repository revision differs from its pin.')
    items=[]
    for entry in info['siblings']:
        filename=entry['rfilename']
        if not any(fnmatch.fnmatch(filename,pattern) for pattern in patterns):continue
        item=hf(repo,revision,filename,name+'/'+filename,entry.get('lfs',{}).get('sha256'),entry.get('size'))
        if not item['sha256']:item['git_sha1']=entry.get('blobId')
        if not item.get('sha256') and not item.get('git_sha1'):raise ValueError('Missing remote file identity: '+filename)
        items.append(item)
    for pattern in patterns:
        if not any(fnmatch.fnmatch(i['path'].removeprefix(name+'/'),pattern) for i in items):
            raise ValueError(f'Missing model asset: {repo}/{pattern}')
    return items


def obtain(item,opener,reuse_cache=None):
    target=PRETRAINED/item['path']
    if not target.resolve().is_relative_to(PRETRAINED.resolve()):raise ValueError('Invalid model destination.')
    if target.exists():verify(target,item);print('Verified '+item['path'],flush=True);return
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.partial')
    if reuse_cache is not None:
        candidates=[item['path'],'weights/'+item['path'],'part3/weights/'+item['path'],*item.get('candidates',[])]
        for relative in candidates:
            source=reuse_cache/relative
            if not source.is_file():continue
            try:verify(source.resolve(),item)
            except ValueError:continue
            shutil.copyfile(source,temporary);verify(temporary,item);temporary.replace(target)
            print('Reused verified cache: '+item['path'],flush=True);return
    expected=item.get('size',0) or 0
    if shutil.disk_usage(PRETRAINED).free<expected+4*1024**3:raise RuntimeError('Insufficient space for the next model file.')
    for attempt in range(5):
        offset=temporary.stat().st_size if temporary.exists() else 0
        try:
            headers={'Range':f'bytes={offset}-'} if offset else {}
            with open_url(opener,item['url'],headers) as response:
                if offset and response.status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise ValueError('Download resume range differs from the requested offset.')
                    mode='ab'
                else:mode='wb'
                with temporary.open(mode) as stream:shutil.copyfileobj(response,stream,8*1024*1024)
            verify(temporary,item);temporary.replace(target)
            print('Downloaded and verified: '+item['path'],flush=True);return
        except urllib.error.HTTPError as error:
            if error.code in (401,403):
                raise RuntimeError('Model access was denied. Accept the upstream terms and set HF_TOKEN, or place the official file at '+str(target)) from None
            if attempt==4:raise
        except (OSError,ValueError):
            if expected and temporary.exists() and temporary.stat().st_size>=expected:temporary.unlink()
            if attempt==4:raise
        time.sleep(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',choices=('part1','part2','part3','artifixer','all'))
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--list',action='store_true',help='Print sources and destinations without downloads.')
    mode.add_argument('--check',action='store_true',help='Verify files already downloaded by this script.')
    parser.add_argument('--reuse-cache',type=Path,help='Optionally copy checksum-verified files from an existing project cache.')
    parser.add_argument('--direct',action='store_true',help='Connect without environment proxy settings.')
    args=parser.parse_args()
    fixed,bundles=specifications(args.profile)
    if args.list:
        for item in fixed:print(item['path']+' <- '+item['url'])
        for name,repo,revision,patterns in bundles:print(name+'/ <- '+repo+' @ '+revision+' | '+', '.join(patterns))
        return
    receipt=PRETRAINED/'.asset_manifest.json'
    records=json.loads(receipt.read_text()) if receipt.exists() else {}
    if args.check:
        items=list(fixed)
        for name,repo,revision,patterns in bundles:
            matches=[v for v in records.values() if v['path'].startswith(name+'/')]
            if not matches:raise ValueError('No verified download record for '+name+'; run the download command first.')
            for pattern in patterns:
                if not any(fnmatch.fnmatch(v['path'].removeprefix(name+'/'),pattern) for v in matches):raise ValueError('Incomplete model directory: '+name)
            items+=matches
        for item in items:verify(PRETRAINED/item['path'],item)
        print(f'Verified {len(items)} model files for {args.profile}.');return
    opener=urllib.request.build_opener(Redirect(),*( [urllib.request.ProxyHandler({})] if args.direct else []))
    items=list(fixed)
    for bundle in bundles:items+=resolve_bundle(bundle,opener)
    PRETRAINED.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (PRETRAINED/'.download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for item in items:
            obtain(item,opener,args.reuse_cache)
            records[item['path']]={k:v for k,v in item.items() if k!='candidates'}
            temporary=receipt.with_suffix('.tmp');temporary.write_text(json.dumps(records,indent=2)+'\n');temporary.replace(receipt)
    print(f'Complete: {args.profile} assets are in {PRETRAINED}.')


if __name__=='__main__':main()
