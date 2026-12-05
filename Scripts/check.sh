#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == --help || $# == 0 ]]; then
    echo 'Usage: bash Scripts/check.sh part1|part2|part3|artifixer [--weights] [--local-only]'
    echo 'Read-only CPU import/path checks. No training, model loading or downloads.'
    exit 0
fi
profile="$1"; shift
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/environment.sh" "$profile"
export CUDA_VISIBLE_DEVICES=
exec "$CV_PYTHON" -B "$P4_ROOT/Scripts/check_environment.py" "$profile" "$@"
