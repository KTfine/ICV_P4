#!/usr/bin/env bash
# Install project dependencies into an explicit environment, without model weights.
set -euo pipefail
if [[ $# == 0 || "${1:-}" == --help ]]; then
    echo 'Usage: bash Scripts/install.sh part1|part2|part3|artifixer [--dry-run]'
    echo 'Requires Python 3.12 (CV_SETUP_PYTHON; Part1 also supports 3.11), Git, a compiler and the selected CUDA toolkit.'
    echo 'Part3 requires Part2 plus a separately installed ArtiFixer environment.'
    exit 0
fi
profile="$1"; shift
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
[[ $# == 0 ]] || { echo 'Unknown installer argument.' >&2; exit 2; }
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$scripts/environment.sh" "$profile" --paths-only
cd "$P4_ROOT"
run() {
    if "$dry_run"; then printf ' %q' "$@"; printf '\n'; else "$@"; fi
}
checkout() {
    local url="$1" revision="$2" destination="$3" recursive="${4:-no}"
    if "$dry_run"; then
        printf 'Pinned source: %s @ %s -> %s\n' "$url" "$revision" "$destination"
        return
    fi
    if [[ -e "$destination" && ! -e "$destination/.git" ]]; then
        # Preserve previously exported source trees; never overwrite them with a clone.
        "$CV_PYTHON" "$scripts/check_environment.py" --verify-export "$destination" "$revision"
        return
    fi
    if [[ ! -e "$destination/.git" ]]; then
        mkdir -p "$(dirname -- "$destination")"
        git clone --no-checkout --filter=blob:none "$url" "$destination"
        git -C "$destination" fetch --depth 1 origin "$revision"
        git -C "$destination" checkout --detach "$revision"
    fi
    [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]] || { echo "Source revision differs: $destination" >&2; exit 1; }
    [[ -z "$(git -C "$destination" diff HEAD --)" ]] || { echo "Source contains tracked edits: $destination" >&2; exit 1; }
    if [[ "$recursive" == yes ]]; then git -C "$destination" submodule update --init --recursive; fi
    if [[ "$recursive" == gaussian ]]; then
        # Training needs the native kernels, not the separate interactive viewer.
        git -C "$destination" submodule update --init --recursive -- submodules/simple-knn submodules/diff-gaussian-rasterization submodules/fused-ssim
    fi
}
pip_install() { run "$CV_PYTHON" -m pip install "$@"; }
native() { pip_install --no-build-isolation --no-deps "$@"; }

if ! "$dry_run"; then
    [[ "$CV_ENV_PREFIX" == /* && "$CV_ENV_PREFIX" != / ]] || { echo 'Use an absolute dedicated environment prefix.' >&2; exit 2; }
    for other in part1 part2 part3 artifixer; do
        [[ "$other" == "$profile" ]] && continue
        case "$other" in
            part1) other_prefix="$CV_PART1_ENV" ;;
            part2) other_prefix="$CV_PART2_ENV" ;;
            part3) other_prefix="$CV_PART3_ENV" ;;
            artifixer) other_prefix="$CV_ARTIFIXER_ENV" ;;
        esac
        if [[ "$(realpath -m "$other_prefix")" == "$(realpath -m "$CV_ENV_PREFIX")" ]]; then
            echo "Use separate environment prefixes for $profile and $other." >&2; exit 2
        fi
    done
    [[ -x "$CUDACXX" ]] || { echo "CUDA compiler missing: $CUDACXX. Set CV_CUDA124_HOME or CV_CUDA128_HOME." >&2; exit 1; }
    cuda_version=12.8; [[ "$profile" == part1 ]] && cuda_version=12.4
    "$CUDACXX" --version | grep -q "release $cuda_version" || { echo "Expected CUDA $cuda_version." >&2; exit 1; }
    "${CV_SETUP_PYTHON:-python3}" "$scripts/cuda_compat.py" "$CUDA_HOME" --cache "$CV_PROJECT_CACHE"
    if [[ "$profile" == part3 && ! -x "$CV_I3DGS_PYTHON" ]]; then
        echo 'Install Part2 first: bash Scripts/install.sh part2' >&2; exit 1
    fi
    mkdir -p "$CV_PROJECT_CACHE/locks"
    lock_id="$(printf '%s' "$CV_ENV_PREFIX" | sha256sum | cut -d ' ' -f 1)"
    exec 9>"$CV_PROJECT_CACHE/locks/environment-$lock_id.lock"
    flock -n 9 || { echo 'Another installer is using this environment.' >&2; exit 2; }
fi
if [[ ! -x "$CV_PYTHON" ]]; then
    if [[ -e "$CV_ENV_PREFIX" ]] && ! "$dry_run"; then
        echo "Existing directory has no Python; refusing to overwrite: $CV_ENV_PREFIX" >&2; exit 1
    fi
    run "${CV_SETUP_PYTHON:-python3.12}" -m venv "$CV_ENV_PREFIX"
fi
export PATH="$CV_ENV_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
# Ignore machine-specific pip.conf files, including old Part1 constraint paths.
export PIP_CONFIG_FILE=/dev/null

# Pip receives only the selected section, never the conflicting whole catalog.
# Temporary flat files also support pip's native-build constraint option.
selector_python="${CV_SETUP_PYTHON:-python3}"
requirements_dir='<temporary-requirements>'
if ! "$dry_run"; then
    selector_python="$CV_PYTHON"
    requirements_dir="$(mktemp -d "${TMPDIR:-/tmp}/cv-requirements.XXXXXX")"
    trap 'rm -rf -- "$requirements_dir"' EXIT
fi
export_section() {
    local section="$1" content
    content="$("$selector_python" -B "$scripts/dependencies.py" "$section")"
    if "$dry_run"; then
        printf 'Dependency section: requirements.txt [%s] -> %s/%s.txt\n' "$section" "$requirements_dir" "$section"
    else
        printf '%s\n' "$content" > "$requirements_dir/$section.txt"
    fi
}
install_torch() {
    local section="$1" wheel_index="$2" specifications
    local -a packages
    specifications="$("$selector_python" -B "$scripts/dependencies.py" "$section" --packages torch torchvision)"
    mapfile -t packages <<< "$specifications"
    pip_install "${packages[@]}" --index-url "$wheel_index"
}
export_section build
case "$profile" in
    part1) export_section part1 ;;
    part2) export_section part2 ;;
    part3) export_section part2; export_section part3; export_section part3-had ;;
    artifixer) export_section part3-artifixer ;;
esac
pip_install -r "$requirements_dir/build.txt"

install_i3dgs_stack() {
    local base="$CV_PROJECT_CACHE/upstream"
    checkout https://github.com/graphdeco-inria/i3dgs.git cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42 "$base/i3dgs" yes
    checkout https://github.com/ByteDance-Seed/Depth-Anything-3.git 40674546e40144452ec93035ac77d762f4b5d16f "$base/Depth-Anything-3"
    checkout https://github.com/gmberton/MegaLoc.git 5fe0dd697c4a70ba3e23607f6716ab3c606b16db "$base/MegaLoc"
    checkout https://github.com/rahul-goel/fused-ssim.git a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38 "$base/fused-ssim" yes
    checkout https://github.com/graphdeco-inria/graphdecoviewer.git e38ebe5b1aa663a0cb3e1f06a2383f9128ef56b4 "$base/graphdecoviewer" yes
    install_torch part2 https://download.pytorch.org/whl/cu128
    pip_install -r "$requirements_dir/part2.txt"
    pip_install --no-build-isolation -c "$requirements_dir/part2.txt" "$base/Depth-Anything-3" "$base/graphdecoviewer"
    native "$base/i3dgs/submodules/simple-knn" "$base/i3dgs/submodules/diff-gaussian-rasterization" "$base/fused-ssim"
}

case "$profile" in
    part1)
        base="$P4_RUNTIME/external"
        checkout https://github.com/facebookresearch/vggt.git a288dd0f14786c93483e45524328726ab7b1b4ce "$base/vggt"
        checkout https://github.com/facebookresearch/vggt-omega.git 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6 "$base/vggt-omega"
        checkout https://github.com/ByteDance-Seed/depth-anything-3.git 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 "$base/depth-anything-3"
        checkout https://github.com/graphdeco-inria/gaussian-splatting.git 54c035f7834b564019656c3e3fcc3646292f727d "$base/gaussian-splatting" gaussian
        install_torch part1 https://download.pytorch.org/whl/cu124
        pip_install -r "$requirements_dir/part1.txt"
        native "$base/gaussian-splatting/submodules/simple-knn" "$base/gaussian-splatting/submodules/diff-gaussian-rasterization"
        ;;
    part2) install_i3dgs_stack ;;
    part3)
        install_i3dgs_stack
        pip_install -r "$requirements_dir/part3.txt"
        checkout https://github.com/xiaoc7/GeoQuery.git 8439c4ffdf87783c9dbc29329c72df77ab13e01d "$CV_PROJECT_CACHE/upstream/GeoQuery"
        checkout https://github.com/naver/mast3r.git f5209afc300cec36239a7ac992263f36847bbba0 "$CV_PROJECT_CACHE/upstream/mast3r" yes
        checkout https://github.com/xiliu8006/HAD.git 484afb4ef24fb62de56c2233123e8030cb82c604 "$CV_PART3_CACHE/upstream/HAD"
        pip_install --no-deps --target "$CV_PART3_CACHE/had_dependencies" -r "$requirements_dir/part3-had.txt"
        hibs="$CV_PROJECT_CACHE/hibs-part3"
        checkout https://github.com/lfranke/hibs.git 45c4b728173b83e8610cee1901a49e66b36aa411 "$hibs/upstream/hibs"
        checkout https://github.com/nv-tlabs/ppisp.git a247368047651db2e03e6f97a36e4f5bebbe5c5f "$hibs/upstream/ppisp" yes
        native --target "$hibs/site-packages" "$hibs/upstream/hibs/submodules/faster-beta-splatting" "$hibs/upstream/ppisp"
        ;;
    artifixer)
        checkout https://github.com/nv-tlabs/ArtiFixer.git 58063e77ea9d19b5b2b0faf4ec41d8b8d7cdb5f0 "$CV_ARTIFIXER_SOURCE"
        camera_repo="$CV_PROJECT_CACHE/upstream/3DGRUT-ArtiFixer"
        checkout https://github.com/nv-tlabs/3DGRUT-ArtiFixer.git 6e913637ac3c1430f42619377db5dd0bb996e0a7 "$camera_repo"
        run mkdir -p "$CV_ARTIFIXER_CAMERA_SOURCE/threedgrut/datasets"
        run cp "$camera_repo/threedgrut/datasets/camera_models.py" "$CV_ARTIFIXER_CAMERA_SOURCE/threedgrut/datasets/camera_models.py"
        install_torch part3-artifixer https://download.pytorch.org/whl/cu128
        pip_install -r "$requirements_dir/part3-artifixer.txt"
        ;;
esac
run "$CV_PYTHON" -m pip check
run "$CV_PYTHON" -B "$scripts/check_environment.py" "$profile" --local-only
if "$dry_run"; then
    echo "Plan only for $profile; no environments, sources, weights or experiments were changed."
else
    echo "Environment setup finished for $profile. Pretrained weights and experiments were not downloaded or run."
fi
