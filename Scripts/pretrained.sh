#!/usr/bin/env bash
# Model download/checking uses only Python's standard library and no GPU.
set -euo pipefail
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec "${CV_DOWNLOAD_PYTHON:-python3}" -B "$scripts/pretrained.py" "$@"
