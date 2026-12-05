# Part2 Tools

`../run_experiment.py` is the experiment entry point. Tools contains executable
code and documentation. Image lists, estimated
cameras and past experiment records are not configuration inputs here.

| Directory | Responsibility |
| --- | --- |
| `configs/` | Parameters and source/weight constants |
| `data/` | Read shared Data and execute split/sampling rules |
| `models/` | Reconstruction models and retained components |
| `execution/` | Schedule experiments and configure runtime dependencies |
| `metrics/` | Render held-out views and calculate metrics |
| `records/` | Code that writes, validates and exports results |

`records/` stores Python implementations, not experiment records. Measured CSVs
belong to `../Result/`; figures and retained images belong to `../Output/`.
JSON requests, logs and resume state live in `CV_PROJECT_CACHE/runs/PartN/<run>/`. Shared inputs come from
project-level `Data/`, trained states from `Checkpoint/`, and downloaded weights
from `Pretrained/`. Third-party source/build caches stay outside the repository
under `CV_PROJECT_CACHE` (Part 1 uses its `part1-runtime/` subdirectory).

| Module | Function |
| --- | --- |
| `configs/settings.py` | Baseline/tuned numerical presets |
| `data/dataset.py` | Shared splits, training inputs and RGB transforms |
| `data/sampling.py` | Deterministic spatial coverage and traversal |
| `data/cameras.py` | Train-only alignment and evaluation cameras |
| `models/i3dgs.py` | Official incremental reconstruction adapter |
| `execution/experiment.py` | Matched Full/Sparse execution for all, course or bonus scenes |
| `execution/runtime.py` | Official source/runtime and pretrained loading |
| `records/checkpoints.py` | Save reusable native-model training provenance |

Environment setup and shell launchers live in project-level [Scripts](../../Scripts/).
The `part2` profile reads `[part2]` in project-level
[requirements.txt](../../requirements.txt). Shared attribution is in
[THIRD_PARTY.md](../../THIRD_PARTY.md). `execution/runtime.py`
retains only the runtime configuration and official-model compatibility adapters.
