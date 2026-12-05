# Part 1: camera initialization followed by conventional 3DGS

## Research question and implementation

How much does the quality of image-estimated cameras and points affect Gaussian reconstruction? We compare **COLMAP, VGGT, VGGT-Omega and DA3** on the same Full training images from Waymo, DL3DV, Re10K, Counter and Garden. Each initializer exports cameras and an initial point cloud to the same conventional 3D Gaussian Splatting optimizer. References are used only under the shared [data and evaluation protocol](../Data/README.md).

COLMAP uses feature matching, triangulation and bundle adjustment. VGGT and VGGT-Omega predict cameras and dense geometry, which are converted to the common export format. VGGT-Omega uses the 1B-416 Reproduction checkpoint with balanced 416 preprocessing; this is not the original self-supervised checkpoint. DA3 uses its official GIANT ray-pose prediction. Neural initialization uses the frozen confidence filtering and 100,000-point cap. Initializer variants assisted by reference intrinsics are excluded from this comparison.

All **20 cases** use seed 42 and are compared at **3,000 steps**. The three course scenes retain the 3k states from their original 15k trajectories, with validation at 1k/3k/5k/7k/9k/11k/13k/15k. Counter and Garden were freshly trained to the exact 3k save on the same optimizer trajectory: the 15k optimizer configuration, original 30k position-learning-rate schedule and density-control schedule remain unchanged. Counter/Garden have no validation set. The separate convergence figure covers the course scenes only.

![Part 1 workflow: RGB initialization, common Gaussian optimization and held-out rendering](Output/part1_pipeline.png)

Each initializer is run independently, followed by the same fixed-camera 3DGS optimization. Test cameras are transformed using training-only alignment. The title-free figure retains only the main data flow; image, camera and Gaussian icons are schematic.

## Qualitative comparison

Columns are Waymo, DL3DV, Re10K, Counter and Garden. Rows show the reference image followed by COLMAP, VGGT, VGGT-Omega and DA3 reconstructions at the same fixed middle test view. All frames are complete images; there are no local enlargement panels.

![Part 1 reference and four-initializer rendering comparison](Output/initialization_comparison.png)

Every displayed reconstruction is a native 3k render. Counter uses test view `DSCF5969` and Garden uses `DSC08044`, selected by the same fixed middle-test-view rule as the course scenes. Raw renders follow `Output/Images/<scene>/<initializer>/<image_id>_render.png`.

## Table 1 — Initialization, rendering quality and cost

Each quality score averages the whole test set. Bold marks the best displayed value within each scene; arrows indicate the preferred direction. nATE is normalized camera-center error, and rotation error is measured in degrees. Course timings belong to the original RTX A6000 runs; Counter/Garden timings were measured on RTX 4090 GPUs. Compare costs within the same scene and hardware. These are observed wall times on a shared server, not hardware-normalized speed estimates.

<!-- BEGIN TABLE PART1 -->

| Scene | Initializer | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | nATE (%) ↓ | Rotation (°) ↓ | Init. (s) ↓ | Total (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Waymo | COLMAP | 21.457 | 0.7824 | 0.4548 | **0.8258** | 0.631 | 272.62 | 479.31 |
| Waymo | VGGT | 19.223 | 0.7625 | 0.5175 | 2.4934 | 1.070 | 52.72 | 381.60 |
| Waymo | VGGT-Omega | 21.163 | 0.7841 | 0.4857 | 0.8976 | 0.689 | 43.25 | **318.89** |
| Waymo | DA3 | **22.653** | **0.8036** | **0.4479** | 1.0448 | **0.630** | **40.97** | 352.19 |
| DL3DV | COLMAP | **24.143** | **0.7901** | 0.1863 | **0.3467** | **0.277** | **30.12** | **52.26** |
| DL3DV | VGGT | 19.575 | 0.5496 | 0.2303 | 0.8383 | 0.540 | 146.41 | 177.74 |
| DL3DV | VGGT-Omega | 22.440 | 0.7160 | **0.1455** | 0.3898 | 0.298 | 50.00 | 81.41 |
| DL3DV | DA3 | 23.790 | 0.7742 | 0.2162 | 0.4619 | 0.315 | 131.06 | 160.83 |
| Re10K | COLMAP | 16.740 | 0.6225 | 0.1529 | 0.8875 | 0.599 | 54.43 | 77.48 |
| Re10K | VGGT | 11.354 | 0.3167 | 0.5034 | 3.6443 | 3.963 | 89.05 | 119.73 |
| Re10K | VGGT-Omega | **18.753** | **0.6771** | **0.1385** | **0.8201** | 0.879 | **36.82** | **65.78** |
| Re10K | DA3 | 14.429 | 0.4942 | 0.2431 | 2.0255 | **0.333** | 80.59 | 109.29 |
| Counter | COLMAP | **25.374** | **0.8235** | **0.3711** | **0.0376** | **0.028** | 201.76 | 316.76 |
| Counter | VGGT | 18.021 | 0.6048 | 0.5704 | 1.1401 | 0.691 | 49.84 | 175.69 |
| Counter | VGGT-Omega | 19.048 | 0.6266 | 0.5324 | 0.6361 | 0.458 | **39.61** | **166.70** |
| Counter | DA3 | 21.959 | 0.6930 | 0.4962 | 0.3839 | 0.353 | 45.66 | 190.21 |
| Garden | COLMAP | **23.246** | **0.6298** | **0.3409** | **0.0614** | **0.044** | 79.91 | 166.41 |
| Garden | VGGT | 18.963 | 0.3201 | 0.5170 | 0.9549 | 0.358 | 34.88 | 121.09 |
| Garden | VGGT-Omega | 18.203 | 0.2806 | 0.5006 | 0.5665 | 0.401 | **30.04** | **113.55** |
| Garden | DA3 | 19.318 | 0.3338 | 0.6016 | 0.9444 | 0.525 | 31.83 | 115.43 |

<!-- END TABLE PART1 -->

Source: [main results](Result/main_results.csv). Paper exports: [table PNG](Output/table1_initialization.png) and [LaTeX table](Output/table1_initialization.tex).

**Finding.** No initializer wins every scene. DA3 gives the highest test PSNR on Waymo, COLMAP on DL3DV, Counter and Garden, and VGGT-Omega on Re10K. Camera and image-quality measures should be considered together; a single initializer ranking does not describe every scene.

## Early validation progress

The figure uses the group's separate dense early-training diagnostic, with the same initializations, splits, seed and optimization schedules as the main study. The original data are available at [commit 147ab27, early3k/validation.csv](https://github.com/KTfine/ICV_P4/blob/147ab27d92bd90fb69f2bfe8ef4e966bfe61cbf8/part1/results/early3k/validation.csv). `Result/convergence.csv` preserves all 213 observations; the project and paper exporters select the 156 measurements on the 200-step grid through 3k. Each marker is a recorded validation-set mean. The horizontal axis begins at zero, but no zero-step value is available or inferred.

Ten runs reach 3k. The Re10K VGGT and DA3 diagnostic runs stop at 600 and 700 steps, respectively; on the 200-step plotting grid both end at the last available 600-step sample. Missing points are left blank. These are separate early-training repeats, so their endpoints are not substituted for the retained 3k test comparison or joined to the old 15k trajectories. Counter and Garden have no validation observations.

![Validation PSNR over optimization steps for the four initializers](Output/convergence.png)

Source: [validation observations](Result/convergence.csv). Scene labels sit below the axes, and a shared legend is placed outside the plotting area.

## Evidence and reproducibility

All 12 original 3k checkpoints and initialization records were recovered from the published Release and checked against the canonical image/reference metadata. We rendered **316 test images** on an RTX 4090 without retraining. The maximum absolute difference from the historical means was approximately `1.91e-7 dB` for PSNR, `2.09e-8` for SSIM and `3.55e-6` for LPIPS. The main table retains the original quality and training-time measurements; independently verified alignment supplies the absolute ATE records.

Counter and Garden add **eight fresh 3k checkpoints and 216 test renders**, giving **532 native test renders** in total. Counter uses 210 training / 30 test images; Garden uses 161 / 24. The new run uses Python 3.11, PyTorch 2.6.0 with CUDA 12.4 and the same frozen model weights and numerical settings. All test means come from the full held-out sets.

On 24 GiB GPUs, DA3 moves transformer weights between CPU and GPU and clears unused autocast caches to fit the full input sequence. Image count, resolution, precision, global attention and parameters stay unchanged. A three-training-image regression check produced identical depth, confidence, camera poses and intrinsics; full 210-image inference also passed. This runtime policy is recorded in the CSV, and its transfers are included in initialization time.

[Per-image scores](Result/per_image_metrics.csv) and [checkpoint verification](Result/checkpoint_verification.csv) retain the measured evidence. Private JSON/logs are archived outside the repository; figures and tables read the CSVs directly. Native checkpoint files and full rendering assets remain local. The historical A6000 timing must not be compared directly with RTX 4090 costs.

<details>
<summary>Part 1 code and commands</summary>

[`run_experiment.py`](run_experiment.py) is the public entry; [Tools](Tools/README.md) contains initialization, training, scoring and recording code. [Evaluation](Evaluation/) generates the workflow, rendering comparison, table and separate convergence figure. Run from the project root in the configured environment:

```bash
bash Scripts/run.sh part1 --report                # Rebuild figures/tables from Result CSVs
bash Scripts/run.sh part1 --stage prepare          # Prepare derived camera/image adapters
bash Scripts/run.sh part1 --dry-run                # Inspect the 20-case training plan
bash Scripts/run.sh part1 --stage restore-release  # Restore the released 3k models
bash Scripts/run.sh part1 --stage evaluate-release --wait-for-gpu
bash Scripts/run.sh part1 --run bonus_3k_new --datasets bonus --training-iterations 3000 --gpus 1 2 5 7
```

Fresh training uses the pinned Part 1 environment and model assets. The default 15k trajectory saves 3k/15k states; `--training-iterations 3000` stops immediately after the same upstream 3k save without compressing its schedules. Existing completed stages are reused only under identical source/settings/artifact checks. `--gpus` runs independent cases in parallel; the coordinator waits for idle devices and merges records after all requested cases finish.

Environment setup and launchers are centralized in [Scripts](../Scripts/); see the [root environment guide](../README.md#environment-setup-and-execution). Part1 uses the `part1` profile. Tools contains no shell installation/launch scripts.

</details>

Retained Part 1 scenes use `Checkpoint/Part1/<scene>/<initializer>/`, containing the 3k `point_cloud.ply` and its model, predicted-camera and training metadata. New training and restored releases publish this same layout; initialization workspaces and other iterations stay in the external run cache. Downloaded weights are read from `Pretrained/`. The current report combines the 12 verified course measurements with eight fresh Counter/Garden 3k measurements; separate historical 30k display material is archived outside the active report.
