#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
export CUDA_VISIBLE_DEVICES=
export PIP_CACHE_DIR="$P4_ROOT/cache/pip"
mkdir -p external configs logs
exec 9>logs/part1-install.lock
flock -n 9 || { echo 'Another installer holds the lock'; exit 2; }
if [[ ! -e "$P4_ENV/bin/nvcc" ]]; then
    printf '#!/usr/bin/env bash\nexec "%s" "$@"\n' "$CUDACXX" > "$P4_ENV/bin/nvcc"
    chmod +x "$P4_ENV/bin/nvcc"
fi
test "$(command -v nvcc)" = "$P4_ENV/bin/nvcc"
nvcc -V | tee logs/part1-nvcc.txt
grep -q 'release 12.4' logs/part1-nvcc.txt
declare -A commits=(
    [vggt]=a288dd0f14786c93483e45524328726ab7b1b4ce
    [vggt-omega]=48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
    [depth-anything-3]=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
    [gaussian-splatting]=54c035f7834b564019656c3e3fcc3646292f727d
)
for repo in facebookresearch/vggt facebookresearch/vggt-omega ByteDance-Seed/depth-anything-3 graphdeco-inria/gaussian-splatting; do
    name=${repo##*/}
    if [ ! -d "external/$name/.git" ]; then
        git clone --depth 1 "https://github.com/$repo.git" "external/$name"
        git -C "external/$name" fetch --depth 1 origin "${commits[$name]}"
        git -C "external/$name" checkout --detach "${commits[$name]}"
    fi
    test "$(git -C "external/$name" rev-parse HEAD)" = "${commits[$name]}"
done
git -C external/gaussian-splatting submodule update --init --recursive --depth 1 -- submodules/simple-knn submodules/diff-gaussian-rasterization
test -f external/gaussian-splatting/submodules/diff-gaussian-rasterization/third_party/glm/glm/glm.hpp
python -m pip install -c configs/constraints-part1.txt 'cuda-toolkit==12.4.1' 'pycolmap-cuda12==4.2.1' 'lpips==0.1.4' 'joblib==1.5.2'
python -m pip install --no-build-isolation --no-deps ./external/gaussian-splatting/submodules/simple-knn ./external/gaussian-splatting/submodules/diff-gaussian-rasterization
python -m pip install -c configs/constraints-part1-da3-resolved.txt -r configs/requirements-part1-da3-additions-resolved.txt
python -m pip check
python - <<'PY'
import torch, torchvision, pycolmap, simple_knn._C, diff_gaussian_rasterization
assert torch.__version__ == '2.6.0+cu124'
assert torchvision.__version__ == '0.21.0+cu124'
assert torch.version.cuda == '12.4'
assert pycolmap.__version__ == '4.2.1'
print('P1 imports and pinned versions: PASS (CPU-only)')
PY
python -m pip freeze > configs/requirements-part1-installed.txt
conda list --explicit > configs/conda-part1-explicit.txt
python - <<'PY'
import json, subprocess
from pathlib import Path
repos={}
for name in ['vggt','vggt-omega','gaussian-splatting','depth-anything-3']:
    p=Path('external')/name
    repos[name]={'commit':subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip(),'remote':subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip(),'submodules':subprocess.check_output(['git','-C',str(p),'submodule','status','--recursive'],text=True).strip()}
Path('configs/part1-source-lock.json').write_text(json.dumps(repos,indent=2)+'\n')
PY
python scripts/p1_freeze_environment.py
date -u +%FT%TZ > logs/part1-install.complete
