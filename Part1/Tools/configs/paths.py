"""Shared model locations. Readers and writers use the same naming functions."""
from pathlib import Path
import os

PROJECT = Path(__file__).resolve().parents[3]
CACHE = Path(os.environ.get('CV_PROJECT_CACHE', Path.home()/'.cache/cv-project4'))
PART1_RUNTIME = CACHE / 'part1-runtime'
CHECKPOINT = PROJECT / 'Checkpoint'
PRETRAINED = PROJECT / 'Pretrained'
TORCH_HOME = PRETRAINED / 'torch'
HF_HOME = PRETRAINED / 'huggingface'


def run_directory(part, run):
    """Private logs, requests and resume records; public Result contains CSVs only."""
    if part not in ('Part1', 'Part2', 'Part3'):
        raise ValueError('Unknown project Part.')
    return CACHE / 'runs' / part / component(run)


def archive_directory(part):
    if part not in ('Part1', 'Part2', 'Part3'):
        raise ValueError('Unknown project Part.')
    return CACHE / 'archives' / part


def environment_python(profile):
    """Match Scripts/environment.sh, including independently configured workers."""
    names = {'part1':('CV_PART1_ENV','part1'), 'part2':('CV_PART2_ENV','i3dgs'),
             'part3':('CV_PART3_ENV','part3'), 'artifixer':('CV_ARTIFIXER_ENV','artifixer')}
    variable, directory = names[profile]
    override = {'part2':'CV_I3DGS_PYTHON', 'artifixer':'CV_ARTIFIXER_PYTHON'}.get(profile)
    if override and os.environ.get(override):
        return Path(os.environ[override]).expanduser()
    return Path(os.environ.get(variable, CACHE/'envs'/directory)).expanduser()/'bin/python'


def environment_sources():
    """Include common launch/setup code in resumable experiment identities."""
    return [p for p in (PROJECT/'Scripts').glob('*') if p.suffix in ('.py','.sh')] + [
        PROJECT/'requirements.txt']


def component(value):
    value = str(value)
    if not value or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in value):
        raise ValueError(f'Invalid model path component: {value}')
    return value


def part1_directory(run, scene, method):
    return CHECKPOINT / 'Part1' / component(run) / component(scene) / component(method)


def part2_directory(run, setting, scene):
    if setting not in ('full', 'sparse'):
        raise ValueError('Unknown reconstruction setting.')
    return CHECKPOINT / 'Part2' / component(run) / setting / component(scene) / 'model'


def i3dgs_checkpoint(directory, configuration):
    epochs = max(configuration['upstream']['save_at_finetune_epoch'], default=0)
    return Path(directory) / str(epochs) if epochs > 0 else Path(directory)


def part3_directory(run, arm, seed, scene):
    return CHECKPOINT / 'Part3' / component(run) / component(arm) / f'seed{int(seed)}' / component(scene)


def require_checkpoint_directory(path):
    path = Path(path).absolute()
    if not path.resolve().is_relative_to(CHECKPOINT.resolve()) or path == CHECKPOINT:
        raise ValueError(f'Model output must be inside {CHECKPOINT}: {path}')
    return path


def configure_pretrained():
    # Explicit assignment prevents inherited cache settings from redirecting weights.
    os.environ['TORCH_HOME'] = str(TORCH_HOME)
    os.environ['HF_HOME'] = str(HF_HOME)
    os.environ['HF_HUB_CACHE'] = str(HF_HOME / 'hub')
    os.environ['HUGGINGFACE_HUB_CACHE'] = str(HF_HOME / 'hub')
    os.environ['TRANSFORMERS_CACHE'] = str(HF_HOME / 'hub')
