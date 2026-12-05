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


def part1_directory(scene, method):
    if method not in ('colmap', 'vggt', 'omega', 'da3'):
        raise ValueError('Unknown Part 1 initializer.')
    return CHECKPOINT / 'Part1' / component(scene) / method


def part2_directory(preset, setting, scene):
    if preset not in ('baseline', 'tuned') or setting not in ('full', 'sparse'):
        raise ValueError('Unknown reconstruction preset or setting.')
    return CHECKPOINT / 'Part2' / component(scene) / preset / setting


def i3dgs_checkpoint(directory, configuration):
    """Find the final native save in a disposable training workspace."""
    epochs = max(configuration['upstream']['save_at_finetune_epoch'], default=0)
    return Path(directory) / str(epochs) if epochs > 0 else Path(directory)


def part3_directory(arm, scene, stage=None):
    if arm not in ('real_only', 'tuned_i3dgs_hibs', 'ours', 'generation_base',
                   'without_had', 'without_dropout', 'without_artifixer'):
        raise ValueError('Unknown retained Part 3 method.')
    path = CHECKPOINT / 'Part3' / component(scene) / arm
    if arm == 'ours' and stage is not None:
        if stage not in ('R1', 'R2'):
            raise ValueError('The complete method retains R1 and R2 only.')
        return path / stage
    if stage not in (None, 'R2', 'final'):
        raise ValueError('Other methods retain only their final scene.')
    return path


def require_checkpoint_directory(path):
    path = Path(path).absolute()
    if not path.resolve().is_relative_to(CHECKPOINT.resolve()) or path == CHECKPOINT:
        raise ValueError(f'Model output must be inside {CHECKPOINT}: {path}')
    return path


def require_model_directory(path):
    """Allow native training saves in the dedicated disposable workspaces."""
    path = Path(path).absolute()
    roots = (CHECKPOINT, CACHE / 'runs', CACHE / 'experiments',
             Path(os.environ.get('CV_PART3_CACHE', CACHE / 'part3')))
    if not any(path.resolve().is_relative_to(root.resolve()) and path.resolve() != root.resolve()
               for root in roots):
        raise ValueError(f'Model output is outside the project model workspaces: {path}')
    return path


def configure_pretrained():
    # Explicit assignment prevents inherited cache settings from redirecting weights.
    os.environ['TORCH_HOME'] = str(TORCH_HOME)
    os.environ['HF_HOME'] = str(HF_HOME)
    os.environ['HF_HUB_CACHE'] = str(HF_HOME / 'hub')
    os.environ['HUGGINGFACE_HUB_CACHE'] = str(HF_HOME / 'hub')
    os.environ['TRANSFORMERS_CACHE'] = str(HF_HOME / 'hub')
