#!/usr/bin/env bash
# The Python coordinators guard each GPU job; do not wrap them in a second lock.
set -euo pipefail
if [[ "${1:-}" == --help || $# == 0 ]]; then
    echo 'Usage: bash Scripts/run.sh part1|part2|part3 [run_experiment.py arguments]'
    exit 0
fi
profile="$1"; shift
case "$profile" in
    part1) part=Part1 ;;
    part2) part=Part2 ;;
    part3) part=Part3 ;;
    *) echo 'Choose part1, part2 or part3.' >&2; exit 2 ;;
esac
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/environment.sh" "$profile"
exec "$CV_PYTHON" -B "$P4_ROOT/$part/run_experiment.py" "$@"
