#!/usr/bin/env python3
"""Export selected native test views, initial geometry, and validation stages.

CPU export never changes the experiments. Render mode must be launched under
run_gpu.sh and only reads existing checkpoints; it does not optimize anything.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np

SCENES = {
    're10k-1': ('part1-re10k-v2', 'part1-re10k-v2'),
    'waymo-405841': ('part1-waymo-v3', 'part1-waymo-v2'),
    'dl3dv-2': ('part1-dl3dv-v2', 'part1-dl3dv-v2'),
}
METHODS = ('colmap', 'vggt', 'omega')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def selections(frames, split, count=3):
    choices = [f for f in frames if f['split'] == split]
    return [choices[int(i)] for i in np.linspace(0, len(choices)-1, min(count, len(choices)))]


def export_cpu(root, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU export requires CUDA_VISIBLE_DEVICES=')
    from plyfile import PlyData
    from p1_train_support import file_hash
    receipt = {'selection': 'three uniformly spaced ranks of each held-out split, independent of scores', 'scenes': {}}
    for scene, (run, initrun) in SCENES.items():
        manifest = read(root/'data'/run/scene/'scene.json')
        chosen = selections(manifest['frames'], 'test')
        scene_out = output/scene
        scene_out.mkdir(parents=True, exist_ok=True)
        info = {'test_names': [f['name'] for f in chosen], 'validation_names': [f['name'] for f in selections(manifest['frames'], 'val')], 'geometry': {}}
        for frame in chosen:
            target = scene_out/'test'/'reference'/frame['name']
            target.parent.mkdir(parents=True, exist_ok=True)
            source = Path(frame['image_path'])
            if file_hash(source) != frame['image_sha256']:
                raise RuntimeError('RGB content changed: ' + str(source))
            shutil.copyfile(source, target)
            for method in METHODS:
                source = root/'outputs'/run/scene/method/'evaluation/test_30000'/(Path(frame['name']).stem+'_render.png')
                target = scene_out/'test'/method/(Path(frame['name']).stem+'_render.png')
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        for method in METHODS:
            initial = root/'initialization'/initrun/scene/method
            cloud = initial/'points.ply'
            vertices = PlyData.read(str(cloud))['vertex'].data
            xyz = np.column_stack([vertices[k] for k in ('x','y','z')])
            rgb = np.column_stack([vertices[k] for k in ('red','green','blue')])
            alignment = read(root/'outputs'/run/scene/method/'alignment.json')
            rng = np.random.default_rng(42)
            indices = np.sort(rng.choice(len(xyz), min(30000, len(xyz)), replace=False))
            xyz = alignment['scale']*(xyz[indices]@np.asarray(alignment['rotation']).T)+np.asarray(alignment['translation'])
            np.savez_compressed(scene_out/(method+'_initial_cloud.npz'), xyz=xyz, rgb=rgb[indices])
            info['geometry'][method] = {'original_count': len(vertices), 'display_count': len(indices), 'seed': 42,
                'coordinates': 'reference coordinates via original train-fitted Sim3', 'source_sha256': file_hash(cloud)}
        dump(scene_out/'selection.json', info)
        receipt['scenes'][scene] = info
        print('EXPORTED ' + scene, flush=True)
    dump(output/'export.json', receipt)


def render_stages(root, output):
    from p1_train_support import (require_single_gpu_environment, read_protocol, build_camera,
        reference_camera_in_prediction, file_hash, project_path)
    require_single_gpu_environment()
    sys.path.insert(0, str(root/'external/gaussian-splatting'))
    import torch
    from PIL import Image
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import GaussianModel
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.cuda.set_device(0)
    receipts = []
    for scene, (run, initrun) in SCENES.items():
        manifest_path = root/'data'/run/scene/'scene.json'
        for method in METHODS:
            initial = root/'initialization'/initrun/scene/method
            model_path = root/'outputs'/run/scene/method
            manifest, predicted, train_frames, alignment, registration = read_protocol(manifest_path, initial)
            protocol = read(model_path/'training_protocol.json')
            if protocol['manifest_sha256'] != file_hash(manifest_path) or protocol['cameras_sha256'] != file_hash(initial/'cameras.json'):
                raise RuntimeError('Training inputs changed')
            pipeline_parser = argparse.ArgumentParser()
            pipeline = PipelineParams(pipeline_parser).extract(pipeline_parser.parse_args([]))
            for key, value in protocol['pipeline'].items():
                setattr(pipeline, key, value)
            frames = selections(manifest['frames'], 'val')
            for step in (1000, 7000, 30000):
                checkpoint = project_path(model_path/'point_cloud'/f'iteration_{step}'/'point_cloud.ply')
                meta = read(checkpoint.parent/'metadata.json')
                model = GaussianModel(3, 'default')
                model.load_ply(str(checkpoint), False)
                model.active_sh_degree = meta['active_sh_degree']
                with torch.no_grad():
                    for index, frame in enumerate(frames):
                        camera = build_camera(frame, frame.get('K_ref',frame['K']),
                            reference_camera_in_prediction(frame.get('c2w_ref',frame['c2w']),alignment), index)
                        prediction = render(camera, model, pipeline, torch.zeros(3,device='cuda'),use_trained_exp=False,separate_sh=False)['render'].clamp(0,1)
                        pixels = (prediction.permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
                        target = output/scene/'stages'/method/str(step)/frame['name']
                        target.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(pixels).save(target)
                        reference = output/scene/'stages'/'reference'/frame['name']
                        reference.parent.mkdir(parents=True, exist_ok=True)
                        if not reference.exists():
                            shutil.copyfile(frame['image_path'], reference)
                        del camera, prediction
                receipts.append({'scene':scene,'method':method,'iteration':step,'active_sh_degree':model.active_sh_degree,
                    'gaussian_count':len(model.get_xyz),'checkpoint_sha256':file_hash(checkpoint),'view_names':[f['name'] for f in frames]})
                dump(output/'stages.json', {'purpose':'Fixed validation views of saved checkpoints; no training or checkpoint selection', 'renders':receipts})
                print(f'RENDERED {scene} {method} {step}', flush=True)
                del model
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['cpu','render'], required=True)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, default=Path('outputs/part1-publication-assets'))
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root/args.out).resolve()
    if not output.is_relative_to(root):
        raise ValueError('Exports must stay inside project')
    output.mkdir(parents=True, exist_ok=True)
    (export_cpu if args.mode == 'cpu' else render_stages)(root,output)


if __name__ == '__main__':
    main()
