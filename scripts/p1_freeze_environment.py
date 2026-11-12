"""Record and protect the installed P1 environment without accessing a GPU."""
import configparser
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path(os.environ.get('P4_ENV', sys.prefix)).resolve()
assert Path(sys.prefix) == PREFIX
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run as a CPU setup command'
import torch
import torchvision
import pycolmap
import simple_knn._C
import diff_gaussian_rasterization
assert torch.__version__ == '2.6.0+cu124'
assert torchvision.__version__ == '0.21.0+cu124'
assert pycolmap.__version__ == '4.2.1'
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
packages = {}
for dist in metadata.distributions():
    name = re.sub(r'[-_.]+', '-', dist.metadata['Name']).lower()
    packages[name] = dist.version
resolved = ROOT / 'configs/constraints-part1-resolved.txt'
resolved.write_text('# Verified P1 environment; update only after deliberate compatibility testing.\n' +
                    ''.join(f'{name}=={version}\n' for name, version in sorted(packages.items())))
# pip's per-environment configuration also applies when Python is invoked directly.
site_config = PREFIX / 'pip.conf'
parser = configparser.RawConfigParser()
if site_config.exists():
    parser.read(site_config)
    backup = PREFIX / 'pip.conf.before-p1-lock'
    if not backup.exists():
        shutil.copyfile(site_config, backup)
if not parser.has_section('global'):
    parser.add_section('global')
parser.set('global', 'constraint', str(resolved))
temporary = site_config.with_suffix('.conf.partial')
with temporary.open('w') as stream:
    parser.write(stream)
temporary.replace(site_config)
# A conflicting explicit Torch request must fail without downloads or mutation.
probe = subprocess.run([sys.executable, '-m', 'pip', 'install', '--dry-run', '--no-index',
                        'torch==2.7.1'], capture_output=True, text=True)
combined = probe.stdout + probe.stderr
if probe.returncode == 0 or 'ResolutionImpossible' not in combined or '2.6.0' not in combined:
    raise RuntimeError('Could not demonstrate that the environment constraint blocks Torch drift: ' + combined)
(ROOT / 'logs/part1-constraint-probe.log').write_text(combined)
receipt = dict(verified_at_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
               prefix=str(PREFIX), torch=torch.__version__, torchvision=torchvision.__version__,
               cuda=torch.version.cuda, pycolmap=pycolmap.__version__, packages=packages,
               environment_pip_config=str(site_config), resolved_constraints=str(resolved),
               conflicting_torch_install='rejected_in_dry_run', pip_check='passed',
               note='CPU package/lock validation only; GPU acceptance is recorded in separate smoke reports.')
(ROOT / 'configs/part1-environment.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({k: v for k, v in receipt.items() if k != 'packages'}, indent=2))
