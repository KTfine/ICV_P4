#!/usr/bin/env bash
# Source this file to select a profile; --paths-only is used by the installer.
cv_environment() {
    local profile="${1:-}" mode="${2:-}" prefix
    case "$profile" in
        part1|part2|part3|artifixer) ;;
        *) echo 'Usage: source Scripts/environment.sh part1|part2|part3|artifixer [--paths-only]' >&2; return 2 ;;
    esac
    if [[ -n "$mode" && "$mode" != --paths-only ]]; then
        echo 'Unknown environment option.' >&2; return 2
    fi
    export P4_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    export CV_PROJECT_CACHE="${CV_PROJECT_CACHE:-$HOME/.cache/cv-project4}"
    export CV_PART3_CACHE="${CV_PART3_CACHE:-$CV_PROJECT_CACHE/part3}"
    export CV_PART1_ENV="${CV_PART1_ENV:-$CV_PROJECT_CACHE/envs/part1}"
    export CV_PART2_ENV="${CV_PART2_ENV:-$CV_PROJECT_CACHE/envs/i3dgs}"
    export CV_PART3_ENV="${CV_PART3_ENV:-$CV_PROJECT_CACHE/envs/part3}"
    export CV_ARTIFIXER_ENV="${CV_ARTIFIXER_ENV:-$CV_PROJECT_CACHE/envs/artifixer}"
    export CV_I3DGS_PYTHON="${CV_I3DGS_PYTHON:-$CV_PART2_ENV/bin/python}"
    export CV_ARTIFIXER_PYTHON="${CV_ARTIFIXER_PYTHON:-$CV_ARTIFIXER_ENV/bin/python}"
    export CV_ARTIFIXER_SOURCE="${CV_ARTIFIXER_SOURCE:-$CV_PROJECT_CACHE/upstream/ArtiFixer}"
    export CV_ARTIFIXER_CAMERA_SOURCE="${CV_ARTIFIXER_CAMERA_SOURCE:-$CV_PROJECT_CACHE/upstream/ArtiFixer_camera_deps}"
    export P4_RUNTIME="$CV_PROJECT_CACHE/part1-runtime"
    case "$profile" in
        part1)
            prefix="$CV_PART1_ENV"
            export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
            export CUDA_HOME="${CV_CUDA124_HOME:-$CV_PROJECT_CACHE/cuda-12.4}"
            export TORCH_CUDA_ARCH_LIST="${CV_CUDA_ARCH_LIST:-8.6}"
            export TORCH_EXTENSIONS_DIR="$P4_RUNTIME/cache/torch_extensions"
            export XDG_CACHE_HOME="$P4_RUNTIME/cache"
            export P4_ENV="$prefix"
            ;;
        part2|part3)
            if [[ "$profile" == part2 ]]; then prefix="$CV_PART2_ENV"; else prefix="$CV_PART3_ENV"; fi
            export CUDA_HOME="${CV_CUDA128_HOME:-$CV_PROJECT_CACHE/cuda-12.8}"
            export TORCH_CUDA_ARCH_LIST="${CV_CUDA_ARCH_LIST:-8.9}"
            export TORCH_EXTENSIONS_DIR="$CV_PROJECT_CACHE/torch_extensions"
            export XDG_CACHE_HOME="$CV_PROJECT_CACHE/cache"
            unset P4_ENV
            ;;
        artifixer)
            prefix="$CV_ARTIFIXER_ENV"
            export CUDA_HOME="${CV_CUDA128_HOME:-$CV_PROJECT_CACHE/cuda-12.8}"
            export TORCH_CUDA_ARCH_LIST="${CV_CUDA_ARCH_LIST:-8.9}"
            export TORCH_EXTENSIONS_DIR="$CV_PROJECT_CACHE/artifixer_extensions"
            export XDG_CACHE_HOME="$CV_PROJECT_CACHE/cache"
            unset P4_ENV
            ;;
    esac
    export CV_ENV_PROFILE="$profile" CV_ENV_PREFIX="$prefix" CV_PYTHON="$prefix/bin/python"
    export CUDA_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
    export TORCH_HOME="$P4_ROOT/Pretrained/torch" HF_HOME="$P4_ROOT/Pretrained/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/hub"
    export PIP_CACHE_DIR="$CV_PROJECT_CACHE/pip_cache" CUPY_CACHE_DIR="$CV_PROJECT_CACHE/cupy_cache"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    export MAX_JOBS="${CV_BUILD_JOBS:-4}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
    unset PYTHONPATH PYTHONHOME
    [[ "$mode" == --paths-only ]] && return 0
    if [[ ! -x "$CV_PYTHON" ]]; then
        echo "Missing environment: $CV_PYTHON. Run bash Scripts/install.sh $profile, or set the corresponding CV_*_ENV prefix." >&2
        return 1
    fi
    # Explicit interpreter paths also support existing Conda prefixes and venvs.
    export PATH="$prefix/bin:$CUDA_HOME/bin:$PATH"
    cd "$P4_ROOT" || return 1
}
cv_environment "$@"
