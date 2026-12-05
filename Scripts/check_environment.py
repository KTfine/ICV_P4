"""Read-only environment/source checks; never load weights or initialize CUDA."""
import argparse
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def verify_export(directory, revision):
    """Accept an audited source export without overwriting its contents."""
    directory = Path(directory)
    path = directory / 'source_manifest.json'
    if not path.is_file():
        raise ValueError(f'{directory} is an unversioned export. Keep it for the existing environment; use a clean CV_PROJECT_CACHE for a fresh install.')
    record = json.loads(path.read_text())
    if record.get('commit', record.get('revision')) != revision:
        raise ValueError(f'Source export revision differs: {directory}')
    for item in record.get('files', record.get('tree', [])):
        if item.get('type', 'blob') != 'blob':
            continue
        file = directory / item['path']
        if not file.is_file() and file.suffix in ('.png', '.jpg', '.webp'):
            continue
        data = file.read_bytes()
        value = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if value != item['sha']:
            raise ValueError(f'Source export file differs: {file}')


def check(profile, weights=False, local_only=False, cache_directory=None):
    from Part1.Tools.configs.paths import CACHE, PART1_RUNTIME, PRETRAINED, environment_python
    failures = []

    def probe(label, function):
        try:
            value = function()
            print(f'PASS {label}' + (f': {value}' if isinstance(value,(str,int,float)) else ''))
        except Exception as error:
            failures.append(label)
            print(f'FAIL {label}: {type(error).__name__}: {error}')

    def version(name, expected):
        # PyPI's Linux Torch wheel omits the CUDA suffix in package metadata;
        # the runtime version identifies the actual CUDA build for both indexes.
        actual = importlib.import_module(name).__version__ if name in ('torch','torchvision') else metadata.version(name)
        if actual != expected:
            raise ValueError(f'Expected {expected}, found {actual}')
        return actual

    def file(path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return str(path)

    def module(name):
        importlib.import_module(name)

    from Scripts.dependencies import pinned_versions
    names = ['torch', 'torchvision']
    if profile in ('part3', 'artifixer'):
        names += ['diffusers', 'transformers', 'huggingface-hub']
    expected = pinned_versions(profile, names)
    cuda_build = '+cu124' if profile == 'part1' else '+cu128'
    for name in ('torch', 'torchvision'):
        expected[name] += cuda_build
    print(f'Profile: {profile}\nPython: {sys.executable}\nProject: {PROJECT}')
    for name, wanted in expected.items():
        probe(name, lambda n=name, v=wanted: version(n, v))
    imports = ['torch', 'torchvision', 'numpy', 'PIL', 'scipy']
    if profile != 'artifixer':
        imports += ['cv2', 'lpips', 'simple_knn._C', 'diff_gaussian_rasterization']
    if profile == 'part1':
        imports += ['pycolmap', 'einops', 'omegaconf']
        sources = [PART1_RUNTIME/'external'/name/file_name for name,file_name in
                   [('gaussian-splatting','train.py'), ('vggt','vggt/models/vggt.py'),
                    ('vggt-omega','vggt_omega/models/__init__.py'), ('depth-anything-3','src/depth_anything_3/api.py')]]
    elif profile in ('part2','part3'):
        imports += ['fused_ssim', 'cupy', 'depth_anything_3', 'xformers']
        sources = [CACHE/'upstream'/n/f for n,f in [('i3dgs','train.py'),('MegaLoc','hubconf.py')]]
    else:
        from Part3.Tools.models.components.temporal import assets
        cfg = assets()
        sys.path[:0] = [cfg['source'], cfg['camera_source']]
        imports += ['model_training.pipeline.wan_kv_cache_pipeline', 'model_training.data.utils',
                    'model_eval.checkpoint_loading', 'transformers.models.depth_pro.modeling_depth_pro']
        sources = [Path(cfg['source'])/'model_training/pipeline/wan_kv_cache_pipeline.py',
                   Path(cfg['camera_source'])/'threedgrut/datasets/camera_models.py']
    if profile == 'part3':
        from Part3.Tools.configs.settings import ASSETS
        sys.path.insert(0, str(ASSETS/'had_dependencies'))
        imports += ['diffusers', 'transformers', 'peft', 'easydict', 'piq', 'jaxtyping']
        sources += [CACHE/'upstream/GeoQuery/src/model.py', CACHE/'upstream/mast3r/mast3r/model.py',
                    ASSETS/'upstream/HAD/scripts/run_lvsm_hallucination.py']
        from Part3.Tools.execution.hibs_environment import configure_paths
        probe('HIBS source paths', configure_paths)
        imports += ['faster_beta_splatting', 'ppisp']
    # Some libraries write version markers on import, even in offline mode.
    # Keep those ephemeral markers out of the project's model directories.
    for name in ('HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE',
                 'TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR'):
        os.environ[name]=str(Path(cache_directory)/name.lower())
    for name in imports:
        probe(f'import {name}', lambda n=name: module(n))
    for path in sources:
        probe('source', lambda p=path: file(p))
    if profile == 'part3' and not local_only:
        for child in ('part2','artifixer'):
            executable = environment_python(child)
            def child_check(p=executable, name=child):
                file(p)
                command = [str(p), '-B', str(Path(__file__)), name, '--local-only']
                if weights:
                    command.append('--weights')
                subprocess.run(command, check=True)
            probe(f'{child} subprocess environment', child_check)
    if weights:
        required = {
            'part1': ['VGGT-1B/model.safetensors','VGGT-Omega/vggt_omega_1b_416_reproduce.pt','DA3-GIANT-1.1/model.safetensors'],
            'part2': ['DA3-BASE/model.safetensors','MegaLoc/model.safetensors','Depth-Anything-V2/depth_anything_v2_vits.pth','XFeat/xfeat.pt','XFeat/xfeat-lighterglue.pt'],
            'part3': ['GeoQuery/geoquery_window_size3_down1.pkl','MASt3R/model.safetensors','HAD/ckpt_0000000000010000.pt','sd-turbo/unet/diffusion_pytorch_model.safetensors'],
            'artifixer': ['ArtiFixer/artifixer-1.3b.pt','Wan2.1-T2V-1.3B-Diffusers/model_index.json','DepthPro/config.json'],
        }[profile]
        for relative in required:
            probe('weight', lambda p=PRETRAINED/relative: file(p))
    print(f'Environment check completed: {len(failures)} failure(s). No training or GPU execution.')
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', nargs='?', choices=('part1','part2','part3','artifixer'))
    parser.add_argument('--weights', action='store_true')
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--verify-export', nargs=2, metavar=('DIRECTORY','REVISION'))
    args = parser.parse_args()
    if args.verify_export:
        verify_export(*args.verify_export)
        return 0
    if not args.profile:
        parser.error('Choose an environment profile.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    with tempfile.TemporaryDirectory(prefix='cv-environment-check-') as directory:
        return check(args.profile, args.weights, args.local_only, directory)


if __name__ == '__main__':
    raise SystemExit(main())
