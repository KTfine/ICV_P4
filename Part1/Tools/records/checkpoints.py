"""Publish native Gaussian scenes without training-cache directory layers."""
from pathlib import Path
import os
import shutil
import tempfile
from Part1.Tools.configs.paths import part1_directory, require_checkpoint_directory


def publish(destination, files):
    """Copy only the model payload and the metadata required to load it."""
    destination = require_checkpoint_directory(destination)
    for name, source in files.items():
        if Path(name).name != name or not Path(source).is_file():
            raise ValueError(f'Invalid checkpoint artifact: {name}: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.checkpoint-', dir=destination.parent) as temporary:
        for name, source in files.items():
            shutil.copy2(source, Path(temporary) / name)
        destination.mkdir(parents=True, exist_ok=True)
        if any(p.is_dir() for p in destination.iterdir()):
            raise ValueError('A retained scene directory must contain files only.')
        for name in files:
            os.replace(Path(temporary) / name, destination / name)
        for path in destination.iterdir():
            if path.name not in files:
                path.unlink()
    return destination


def retain_part1(scene, method, model, initialization, manifest):
    model, initialization = Path(model), Path(initialization)
    state = model / 'point_cloud/iteration_3000'
    return publish(part1_directory(scene, method), {
        'point_cloud.ply': state / 'point_cloud.ply',
        'metadata.json': state / 'metadata.json',
        'cameras.json': initialization / 'cameras.json',
        'training_protocol.json': model / 'training_protocol.json',
        'scene.json': Path(manifest),
    })
