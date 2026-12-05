# Part3 Tools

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
| `configs/settings.py` | Refinement parameters and comparison arms |
| `configs/components.py` | Independent HAD/dropout/ArtiFixer switches |
| `data/dataset.py` | Load tuned Part 2 Sparse R0 |
| `data/targets.py` | Execute tuned per-round selection and share generated targets |
| `models/reconstruction.py` | Optimize Gaussians using real and repaired views |
| `models/geometry.py` | Camera interpolation, projection and fusion |
| `models/components/` | BRPO confidence, HAD, dropout and ArtiFixer |
| `models/hibs.py` | Official-component HIBS comparison |
| `execution/r0.py` | Prepare/reuse five Sparse R0 scenes through Part 2 |
| `execution/pipeline.py` | Generate supervision, update R1/R2 and score |
| `execution/experiment.py` | Schedule comparison and component ablations |

The target-view algorithm considers adjacent registered training cameras,
interpolates at one-third/two-thirds, rejects targets below 0.1 shared geometric
support, and uniformly subsamples at most 16 eligible targets. It runs before
each refinement round using that round's current scene: R0 for R1 and R1 for R2.

The final course experiments generated their shared target plans with the tuned
HAD/dropout pipeline before adding ArtiFixer (`without_artifixer`). Counter and
Garden generated them with the complete pipeline (`ours`). The scheduler runs
these producers first, and matched component arms reuse their respective R1/R2
outputs. A comparison-only suite therefore executes three course prerequisites
in addition to its 20 reported cases; the combined suite reuses those same jobs.
No historical run number, image-pair list or camera matrix is an input config.
Generated target IDs/fractions live in Result, and camera matrices are derived
from the current R0 training predictions. Completed outputs are checked before
reuse. The third restoration reference is selected automatically by visible
coverage, with an image-ID tie break, separately for each target and round.

`--prepare-r0 --r0-run N` creates missing tuned Sparse R0 models through Part 2.
`--r0-run N` reads those same Checkpoint paths. ArtiFixer runtime overrides are
`CV_ARTIFIXER_PYTHON`, `CV_ARTIFIXER_SOURCE` and `CV_ARTIFIXER_CAMERA_SOURCE`.
Only the final numerical recipe, complete method, paper controls and component
ablations are retained. This refactor restores the original per-round selection
and final-study dependencies; historical tables are not rewritten by code checks.

Environment setup and shell launchers live in project-level [Scripts](../../Scripts/).
Use the `part3` profile for the coordinator and `artifixer` for the separate teacher;
their dependency sections, HAD overlay and HIBS extension notes are in project-level
[requirements.txt](../../requirements.txt). Shared attribution is in
[THIRD_PARTY.md](../../THIRD_PARTY.md). Both the depth worker and teacher
resolve their interpreter through the shared `environment_python()` helper.
