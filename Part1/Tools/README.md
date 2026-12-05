# Part1 Tools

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
| `configs/settings.py` | Four initializers, five active scenes and the fixed 15k/3k training schedule |
| `configs/paths.py` | Shared Checkpoint, Pretrained and runtime locations |
| `configs/assets.py` | Pretrained/release versions and checksums |
| `data/protocol.py` | Derive all five splits and ordered Sparse inputs |
| `data/splits.py` | Pixel-duplicate isolation and modulo holdouts |
| `data/references.py` | Native/scoring camera adapters from Data |
| `data/course.py` | Prepare native Part 1 images |
| `models/initialization/` | COLMAP, VGGT, Omega and DA3 inference |
| `models/gaussians.py` | Train conventional 3DGS |
| `execution/experiment.py` | Prepare, initialize, train and evaluate |
| `execution/checkpoints.py` | Optional release recovery and rendering |

The dependency specification is the `[part1]` section of project-level
[requirements.txt](../../requirements.txt). Shared attribution is in
[THIRD_PARTY.md](../../THIRD_PARTY.md). Environment setup,
activation, checks and shell launchers live in project-level [Scripts](../../Scripts/).
Data adapters are generated in `CV_PROJECT_CACHE/part1-runtime/data/`. Completed historical numerical
reports remain in Result.

The coordinator supports `--datasets all|course|bonus`. `--training-iterations 3000` stops immediately after the unmodified upstream 3k save, while keeping the 15k optimizer configuration and original learning-rate/densification schedules. Validation is now recorded every 200 steps through 3k, followed by the original later checkpoints for a full 15k run. New result collection replaces an entire scene/method validation trajectory, preventing mixed-run curves. Counter/Garden have no validation partition; they produce no artificial validation observations. The released 3k bundle covers the three course scenes only.

`--gpus 1 2` optionally assigns independent scene/method jobs to two guarded GPU queues. All jobs retain their own seed and configuration; the coordinator writes the combined CSVs only after every requested case completes. The default uses one GPU selected by `--gpu`.

For DA3 sequences with at least 128 images on GPUs below 32 GiB, the initializer moves transformer weights between CPU/GPU and clears unused autocast caches. This changes memory residency only; global attention still sees the complete input sequence. The Part 1 environment defaults to expandable CUDA allocation segments, matching the fresh bonus run.
