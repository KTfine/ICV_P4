# Part 2 — i3dgs experiments

One entry point controls reconstruction, independent evaluation and plotting.
Only i3dgs is retained. This refactor changes organization, not the frozen
baseline/tuned configurations, dataset protocol or quality formulas.

## Start here

Edit `EXPERIMENT` at the top of [run_experiment.py](run_experiment.py).
Activate the Python 3.12 GPU environment described below, then run from the
repository root:

```bash
cd Part2
python -B run_experiment.py --dry-run
python -B run_experiment.py --preset baseline
python -B run_experiment.py --preset tuned
```

Dry runs validate configuration, source revision, data and reference cameras
without starting training, constructing a model or creating a numbered output.
They require the local pinned upstream source to resolve official defaults.
They never install or download anything.

Every formal run executes all three datasets in both Full and Sparse settings.
There is no public single-dataset or Full-only training switch.
Default evaluation is validation. Select `--evaluation-split test` explicitly
after freezing the intended configuration; do not tune on test results.

## Configuration

- `preset`: `baseline` restores the original numerical parameters used in
  historical run 100; `tuned` is the validation-selected native configuration
  used in run 101. Both retain the same RGB-only adapter and numerical fixes.
- `parameter_overrides`: temporary overrides of exposed numerical parameters.
  Presets are not modified. Unknown keys and invalid types are rejected.
- `initialization.strategy`: `native`, `buffered_reliable`,
  `buffered_diverse`, `window_greedy`, `window_dp`, or `geometry_rerank`.
  Window/geometry methods require a frozen training-only `plan_file`.
  `window_scoring` and `geometry` accept partial default overrides.
- `keyframe_supplement`: post-map insertion using chronological, temporal,
  pose or quality coverage. `keyframe_control` uses the extra step budget
  recorded by an earlier compatible treatment run.
- `nonkeyframe_replay`: accepted non-keyframe observations. Schedules are
  `replace_steps`, `additional_epochs`, and `keyframe_control`.
  Only the implemented with-replacement sampler is exposed.
- `execution.mode`: `train_evaluate`, `evaluate_only`, or `plot_only`.
- `saving`: checkpoint retention, all evaluated renders, detailed diagnostics.
  Configuration, scores and minimum provenance are always retained.
- `plotting`: image grids, metric charts and comparison with an earlier run.

Disabled method sections retain the native preset's effective configuration.
Replay and keyframe supplementation cannot be enabled together. Both require
native initialization and positive final fine-tuning epochs; replay additionally
requires disabled color correction. Unsupported combinations fail before a run.

For `additional_epochs`, 0.25 means one observation epoch after every four
keyframe epochs. Each observation epoch draws, with replacement, as many
samples as there are accepted observations. It does not necessarily add 25%
to the optimizer steps. Report actual steps and use matched-compute controls.

The entry file is the user settings location. Preset definitions live in
`config.py`; implementation belongs in `models.py` and `methods/`.

## Modules

| File | Responsibility |
| --- | --- |
| run_experiment.py | Visible switches, CLI and mode selection |
| config.py | Presets, parameter resolution and compatibility checks |
| models.py | Official i3dgs construction, hooks and rendering |
| methods/ | Initialization, selection, supplementation and replay |
| dataset.py | Frozen partitions, uniform Sparse inputs and RGB preparation |
| cameras.py | Reference conventions, Waymo correction and Sim(3) alignment |
| evaluation.py | Image/pose metrics, checkpoint evaluation and comparisons |
| storage.py | Atomic records, provenance checks and numbered outputs |
| plotting.py | Draw stored results without training |
| runtime.py | Local assets, GPU workers, six-job execution and resume |
| splits/ | Unchanged imported partition manifests |
| output/ | Local experiment results; excluded from Git |
| video/ | Local presentation assets; excluded from Git |

## Frozen data protocol

Obtain the exact course-provided scenes; raw images, calibration files, reference
poses and pretrained weights are not redistributed here. Keep original filenames
and bytes. Part2 expects the following local paths relative to the repository:

```text
data/
    405841/FRONT/{rgb,calib,gt,gt_old}/
    DL3DV-2/{rgb/,cameras.json,intrinsics.json}
    Re10k-1/{images/,cameras.json,intrinsics.json}
```

The existing Part1 instructions use `data/course/`. To share those original
files, create local links from `data/405841`, `data/DL3DV-2` and `data/Re10k-1`
to their corresponding `data/course/` directories. Do not substitute Part1's
processed image exports. Frozen manifests verify original image content before
an experiment; changing paths must not change the selected files.

| Dataset | Full train | Sparse train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Waymo-405841 | 159 | 20 | 20 | 20 |
| DL3DV-2 | 245 | 11 | 30 | 31 |
| Re10K-1 | 185 | 10 | 28 | 28 |

Seed is fixed to 42. Partitions and held-out duplicate exclusions follow the
imported ICV_P4 manifests. Sparse uses original ranks 0, stride, ... with stride
10 for Waymo and 30 for DL3DV/Re10K, not every nth surviving training image.
Sparse is a strict subset of Full. This refactor introduces no new deduplication,
endpoint insertion or image substitution.

The model receives ordered training RGB only. Preprocessing includes Waymo
undistortion and maximum dimension 640. Reference extrinsics and held-out RGB
are evaluation-only. One Sim(3), fitted on registered training cameras, maps all
held-out reference cameras into model coordinates. There is no held-out pose
or exposure optimization. Existing references-v3 Waymo correction is applied
exactly once.

Metrics include PSNR ↑, SSIM ↑, LPIPS ↓, training-trajectory ATE RMSE ↓, rotation
error ↓, registration count/rate, initialization/reconstruction time and peak
allocated VRAM. Pose references may be proxies: retain their source units and
do not average ATE across scenes. Checkpoint evaluation inherits reconstruction
cost from its source run. Shared-host timings are not controlled speed claims.

## Output layout

```text
output/<run>/
    parameters.json
    diagnostics.json
    run.log
    full/
        metrics.csv
        per_image_metrics.csv
        <dataset>__<image-id>__full.png
    sparse/
        metrics.csv
        per_image_metrics.csv
        <dataset>__<image-id>__sparse.png
    comparison.csv
    comparison.png
    metrics.png
```

Each setting has three fixed preview images and one CSV row per dataset.
All held-out images are scored, not just the previews. CSVs have no status
column; failures/completion belong in `diagnostics.json`.
Optional all-view PNGs go in `<setting>/renders/<dataset>/`.

`comparison.csv` contains Full, Sparse and Sparse-minus-Full differences.
Cross-run exports are `vs_<reference>_<full|sparse>.csv/png`, with reference,
current and current-minus-reference measurements. Comparisons require identical
training membership, held-out support, reference cameras and metric protocol.

Large checkpoints and worker artifacts remain in
`~/.cache/cv-project4/experiments/i3dgs/<run>/`. Use `CV_PROJECT_CACHE` or
explicit path options to relocate the cache. Disabling checkpoint retention
irreversibly removes only this successful training run's model directories
after evaluation; pretrained assets, data and other runs are untouched.

## Replot, re-evaluate or resume

The following commands are examples for a machine with those local run IDs.
A fresh clone does not include historical results or checkpoints. Run new
experiments first, or restore the corresponding local artifacts; the public
code does not depend on the omitted `video/` or `output/` directories to train.

```bash
python -B run_experiment.py --mode plot_only --source-run 101 --compare-with-run 100
python -B run_experiment.py --mode evaluate_only --source-run 101 --evaluation-split test --dry-run
python -B run_experiment.py --resume --source-run 123 --dry-run
```

Replotting uses no GPU and does not change metrics. Checkpoint evaluation creates
a new numbered run, inherits the source model configuration and verifies its
checkpoint/cameras without training. Retained external artifacts are required.
In this mode the source run, not the current preset selector, defines the model.

Resume applies to new-layout training runs with unchanged scientific settings,
code, GPU, data, references and paths. Restore the original settings, then set
`resume=True` and `source_run`. Completed jobs are verified/reused. Interrupted
workspaces are preserved in external `failed_attempts/` before retrying.
Only a complete six-job run produces a paired comparison. Historical runs
cannot be resumed under the new implementation.

## Environment

Official source: https://github.com/graphdeco-inria/i3dgs

Pinned commit: `cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42`.
Keep source/weights outside the public project. The existing environment uses
Python 3.12, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128 and project-local CUDA
12.8, built for RTX 4090. Install CUDA 12.8 Torch wheels before requirements;
Python requirements alone do not build the official native CUDA extensions.

Pinned dependencies:

- Depth-Anything-3: `40674546e40144452ec93035ac77d762f4b5d16f`
- MegaLoc: `5fe0dd697c4a70ba3e23607f6716ab3c606b16db`
- fused-ssim: `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`
- graphdecoviewer i3dgs-fixes: `e38ebe5b1aa663a0cb3e1f06a2383f9128ef56b4`

Build official diff-gaussian-rasterization/simple-knn with a CUDA 12.8 toolkit
matching the pinned Torch build. Host-specific compiler compatibility fixes may
be required; do not change the reconstruction algorithms to work around an
installation problem. Runtime verifies pinned source and weight hashes.
Imports never download assets.

The default external asset layout is:

```text
~/.cache/cv-project4/
    cuda-12.8/
    upstream/{i3dgs,Depth-Anything-3,MegaLoc,fused-ssim,graphdecoviewer}/
    weights/DA3-BASE/{config.json,model.safetensors}
    weights/MegaLoc/{config.json,model.safetensors}
    torch/hub/checkpoints/vgg16-397923af.pth
    references-v3/{waymo-405841,dl3dv-2,re10k-1}.json
    experiments/i3dgs/
```

The official i3dgs checkout also needs its initialized submodules, XFeat and
LighterGlue assets, and `models/depth_anything_v2_vits.pth`. Acquire upstream
code and weights through their official projects and comply with their
licenses. Expected commits and weight hashes are enforced in `runtime.py`.
Set `CV_PROJECT_CACHE` before running if using another cache location.

For a fresh installation, prepare evaluation-only camera manifests after
placing the original course data. Run this from `Part2/`, using a new
destination if manifests already exist:

```bash
python -B -c "import cameras; raise SystemExit(cameras.main())" \
    --output ~/.cache/cv-project4/references-v3 \
    --waymo-correction fixed-extrinsic
```

With a custom cache, change the output path accordingly. The camera audit uses
training images to check conventions; reference poses never enter reconstruction.
Review any failed convention audit rather than silently bypassing it.

## Git distribution and local history

Only source, dependency declarations and frozen split manifests are tracked.
`.gitignore` excludes `video/`, `output/`, Python caches, local environments
and credentials. The existing Part1 files and result artifacts are independent
of these Part2 exclusions. No raw data or model weights are added by Part2.

Old `i3dgs/Full-View Reconstruction/logs/N` and
`i3dgs/Sparse-View Reconstruction/logs/N` are now
`output/N/full` and `output/N/sparse`; comparisons are at `output/N/`.
IDs and historical CSV/PNG/JSON bytes are unchanged. Setting-level historical
parameter files remain because their hashes are embedded in original PNGs.
New experiments save a single root parameter snapshot.

The original workstation retains `output/legacy_source.zip`,
`output/EXPERIMENT_HISTORY.md` and `video/audit_results.py` for historical
provenance. These files and the existing movie/audio assets are deliberately
not distributed through Git. Their omission does not change either preset,
the input selections, or the independent evaluation rules.
