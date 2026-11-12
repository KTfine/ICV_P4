#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/activate.sh"
if [[ -e configs/resource-migration.pending ]]; then
    echo 'Resource migration is in progress; wait for verified local copies before launching.' >&2
    exit 3
fi
exec python scripts/gpu_guard.py --log logs/gpu-guard.jsonl "$@"
