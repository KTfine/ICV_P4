#!/usr/bin/env bash
# Source this file after selecting a new environment. No global profiles change.
export P4_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${P4_ENV:?Set P4_ENV to your dedicated Conda environment prefix first}"
if [[ -n "${CONDA_BASE:-}" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    echo 'Set CONDA_BASE to your Conda installation.' >&2; return 1
fi
conda activate "$P4_ENV" || return 1
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME BASH_ENV ENV
export CUDA_HOME="${P4_CUDA_HOME:-/usr/local/cuda-12.4}"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export HF_HOME="$P4_ROOT/cache/huggingface" TORCH_HOME="$P4_ROOT/cache/torch"
export XDG_CACHE_HOME="$P4_ROOT/cache" PIP_CACHE_DIR="$P4_ROOT/cache/pip"
export TORCH_EXTENSIONS_DIR="$P4_ROOT/cache/torch_extensions"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export MAX_JOBS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
cd "$P4_ROOT" || return 1
