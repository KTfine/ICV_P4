# Part 3: controlled Sparse refinement and component ablation

## Research question and pipeline

Can repaired novel views improve the tuned Sparse i3dgs scene beyond additional optimization on its real training images? We evaluate Waymo, DL3DV, Re10K, Counter and Garden using the frozen [data and testing protocol](../Data/README.md). Counter and Garden provide indoor/outdoor transfer cases with no validation tuning.

1. **R0:** load the tuned Sparse i3dgs checkpoint and its registered training views.
2. Derive target cameras from adjacent registered training views at 1/3 and 2/3 interpolation fractions. Before each round, use the current scene's depth to filter geometric overlap and uniformly retain at most 16 targets. Matched component comparisons reuse the corresponding round's targets from the producer described below.
3. Apply official **GeoQuery** restoration from both interpolation references and, where geometrically supported, a third real training reference.
4. Fuse/select supported restorations with **HAD**, blend with fixed-weight **ArtiFixer** refinement, and apply **BRPO-style MASt3R confidence masks** to determine usable generated supervision.
5. Jointly optimize the Gaussian scene using original training images and accepted generated views, with **Gaussian dropout**. This produces **R1**; regenerate supervision from R1 and repeat to obtain **R2**.

Camera poses remain fixed. Test RGB never enters generation, confidence estimation or Gaussian optimization. R0/R1/R2 are scored with the same training-only alignment and all test images.

![Part 3 workflow: Sparse R0, repaired-view supervision, Gaussian updates and R1/R2 evaluation](Output/part3_pipeline.png)

The two branches blend HAD-selected GeoQuery restorations with ArtiFixer output. The confidence module combines HAD re-scoring of the blend with BRPO-style masks. Real training views and accepted pseudo views jointly refine the Gaussians; the return arrow regenerates rendered views from the updated scene for the next round. The Render view / Real view block groups the current renders with original Sparse training images; real images remain dataset inputs, not R0 outputs. Cameras, Gaussian count and R0 evaluation alignment remain fixed. The figure is title-free, and all icons and the mask are schematic.

The final numerical recipe uses two rounds of 500 updates, generated-loss weight 0.2, learning-rate scale 1, dropout probability 0.025 and HAD threshold 0.9. GeoQuery uses timestep 199, window 3, float32 and low-resolution mode. ArtiFixer uses 25 context frames and mixing weight 0.5. R2 replaces generated supervision while retaining optimizer moments from R1. Parameters are frozen before the final comparisons.

## Comparison methods

| Method | Purpose and controlled change |
| --- | --- |
| Tuned i3dgs / R0 | The unchanged Sparse reconstruction before refinement |
| Real-only updates / R2 | Same R0, two rounds of 500 updates and two render/loss passes per update; replace generated supervision with a second real training image, matching learning rate, extra-loss weight and dropout |
| Proposed / R1 and R2 | The complete restoration, confidence and regularization pipeline |
| Official HIBS integration | Independent reconstruction from the same Sparse images/order, using official HIBS components and the tuned i3dgs numerical recipe, without a HIBS parameter search |

HIBS estimates its own cameras and uses training-neighbour PPISP appearance without held-out fitting. It is a matched local integration comparator, not an assertion about the best possible HIBS configuration or a universal SOTA ranking.

## Qualitative comparison

Columns correspond to the five scenes. Rows show reference RGB, tuned R0, real-only R2, HIBS and proposed R2. Every method uses the same fixed middle test view within each scene; images are complete frames without local zooms.

![Five-scene reference, R0, real-only, HIBS and proposed reconstruction comparison](Output/part3_render_comparison.png)

## Table 3 — Main Sparse comparison

Scores are means over the complete test set. Bold identifies the best displayed quality/camera value within each scene. The proposed R1 and R2 rows show the effect of successive refinement rounds.

<!-- BEGIN TABLE PART3 MAIN -->

| Scene | Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | ATE ↓ | Time (s)* |
| --- | --- | --- | --- | --- | --- | --- |
| Waymo | Tuned i3dgs | 21.121 | 0.6815 | 0.3926 | 0.2678 | 35.95 |
| Waymo | + Real-only updates | 21.253 | 0.6815 | **0.3776** | 0.2678 | 41.90 |
| Waymo | + Proposed (R1) | 21.474 | 0.6903 | 0.3838 | 0.2678 | 208.47 |
| Waymo | + Proposed (R2) | **21.518** | **0.6908** | 0.3782 | 0.2678 | 472.54 |
| Waymo | + Official HIBS | 20.228 | 0.6507 | 0.4126 | **0.1362** | 24.78 |
| DL3DV | Tuned i3dgs | 22.038 | 0.7072 | 0.2845 | 0.0258 | 22.31 |
| DL3DV | + Real-only updates | 22.106 | 0.7077 | 0.2580 | 0.0258 | 27.60 |
| DL3DV | + Proposed (R1) | 22.342 | 0.7154 | 0.2660 | 0.0258 | 141.06 |
| DL3DV | + Proposed (R2) | **22.355** | **0.7181** | **0.2551** | 0.0258 | 322.12 |
| DL3DV | + Official HIBS | 21.061 | 0.6637 | 0.2973 | **0.0219** | 22.40 |
| Re10K | Tuned i3dgs | 18.917 | 0.7262 | 0.2196 | **0.0057** | 21.05 |
| Re10K | + Real-only updates | 19.057 | 0.7347 | 0.1831 | **0.0057** | 26.76 |
| Re10K | + Proposed (R1) | 19.325 | 0.7410 | 0.1877 | **0.0057** | 101.03 |
| Re10K | + Proposed (R2) | **19.478** | **0.7460** | **0.1778** | **0.0057** | 208.83 |
| Re10K | + Official HIBS | 16.401 | 0.5651 | 0.2610 | **0.0057** | 23.47 |
| Counter | Tuned i3dgs | 19.884 | 0.5891 | 0.3904 | **0.0154** | 36.68 |
| Counter | + Real-only updates | 20.015 | 0.5930 | 0.3798 | **0.0154** | 42.77 |
| Counter | + Proposed (R1) | 20.292 | 0.6088 | 0.3755 | **0.0154** | 359.36 |
| Counter | + Proposed (R2) | **20.436** | **0.6143** | **0.3688** | **0.0154** | 648.42 |
| Counter | + Official HIBS | 19.592 | 0.5702 | 0.3967 | 0.0216 | 36.18 |
| Garden | Tuned i3dgs | 20.154 | 0.5341 | 0.3502 | **0.0132** | 33.34 |
| Garden | + Real-only updates | 19.684 | 0.5355 | 0.3401 | **0.0132** | 39.54 |
| Garden | + Proposed (R1) | **20.591** | **0.5547** | 0.3391 | **0.0132** | 347.43 |
| Garden | + Proposed (R2) | 20.519 | 0.5541 | **0.3341** | **0.0132** | 632.00 |
| Garden | + Official HIBS | 19.842 | 0.4689 | 0.3754 | 0.0237 | 31.72 |

<!-- END TABLE PART3 MAIN -->

\* Time is the recorded cumulative cost, including the original reconstruction and refinement. Historical/cache conditions differ; this column is descriptive and is not used to rank methods as a controlled speed benchmark. Continuation camera errors stay fixed because poses are frozen; HIBS has independently estimated cameras.

Source: [main results](Result/main_results.csv). Paper exports: [table PNG](Output/table3_sparse_methods.png), [LaTeX table](Output/table3_sparse_methods.tex). The [R0/R1/R2 measurements](Result/main_results.csv) preserve per-stage quality differences.

**Finding.** Proposed R2 improves PSNR over tuned R0 on all five scenes, by approximately **0.397 / 0.317 / 0.561 / 0.552 / 0.365 dB** for Waymo / DL3DV / Re10K / Counter / Garden. It also improves each scene's SSIM and LPIPS relative to R0. The matched real-only control does not explain the complete quality gain. More refinement rounds are not uniformly better: Garden reaches higher PSNR at R1 than at R2, although R2 has lower LPIPS.

## Table 4 — Component ablation at R2

Each case retains the same R0, per-round target-camera plan, generation/update budgets and seed 42. Remove HAD, dropout or ArtiFixer individually. **Generation base** removes all three additions while retaining GeoQuery, geometry support and BRPO masking; it is the controlled generation-only arm, not the early historical Part 3 baseline. Without HAD, geometry-supported fusion remains. A possible third restoration reference follows the same visibility rule in every arm and may change as the scene evolves.

Delta is the arm's PSNR minus **All components** on the same scene. Bold marks the best displayed metric within that scene, including ablations that outperform the complete method.

<!-- BEGIN TABLE PART3 ABLATION -->

| Scene | Method | HAD | Dropout | ArtiFixer | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Δ PSNR vs All ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Waymo | Generation base | — | — | — | 21.267 | 0.6815 | 0.3795 | -0.252 |
| Waymo | Without HAD | — | ✓ | ✓ | 21.504 | 0.6896 | 0.3780 | -0.015 |
| Waymo | Without dropout | ✓ | — | ✓ | 21.442 | 0.6875 | **0.3767** | -0.076 |
| Waymo | Without ArtiFixer | ✓ | ✓ | — | 21.405 | 0.6873 | 0.3792 | -0.114 |
| Waymo | All components | ✓ | ✓ | ✓ | **21.518** | **0.6908** | 0.3782 | +0.000 |
| DL3DV | Generation base | — | — | — | 22.066 | 0.7080 | 0.2644 | -0.289 |
| DL3DV | Without HAD | — | ✓ | ✓ | 22.351 | 0.7177 | 0.2558 | -0.003 |
| DL3DV | Without dropout | ✓ | — | ✓ | 22.285 | 0.7160 | **0.2512** | -0.070 |
| DL3DV | Without ArtiFixer | ✓ | ✓ | — | 22.211 | 0.7130 | 0.2648 | -0.143 |
| DL3DV | All components | ✓ | ✓ | ✓ | **22.355** | **0.7181** | 0.2551 | +0.000 |
| Re10K | Generation base | — | — | — | 19.153 | 0.7363 | 0.1831 | -0.325 |
| Re10K | Without HAD | — | ✓ | ✓ | **19.565** | 0.7453 | 0.1781 | +0.087 |
| Re10K | Without dropout | ✓ | — | ✓ | 19.485 | 0.7449 | **0.1762** | +0.007 |
| Re10K | Without ArtiFixer | ✓ | ✓ | — | 19.262 | 0.7413 | 0.1826 | -0.216 |
| Re10K | All components | ✓ | ✓ | ✓ | 19.478 | **0.7460** | 0.1778 | +0.000 |
| Counter | Generation base | — | — | — | 20.068 | 0.5947 | 0.3774 | -0.368 |
| Counter | Without HAD | — | ✓ | ✓ | 20.392 | 0.6107 | 0.3699 | -0.044 |
| Counter | Without dropout | ✓ | — | ✓ | 20.278 | 0.6077 | 0.3703 | -0.158 |
| Counter | Without ArtiFixer | ✓ | ✓ | — | 20.198 | 0.6042 | 0.3735 | -0.238 |
| Counter | All components | ✓ | ✓ | ✓ | **20.436** | **0.6143** | **0.3688** | +0.000 |
| Garden | Generation base | — | — | — | 20.117 | 0.5404 | 0.3349 | -0.403 |
| Garden | Without HAD | — | ✓ | ✓ | 20.425 | 0.5523 | 0.3348 | -0.094 |
| Garden | Without dropout | ✓ | — | ✓ | 20.076 | 0.5472 | **0.3328** | -0.443 |
| Garden | Without ArtiFixer | ✓ | ✓ | — | 20.193 | 0.5447 | 0.3384 | -0.327 |
| Garden | All components | ✓ | ✓ | ✓ | **20.519** | **0.5541** | 0.3341 | +0.000 |

<!-- END TABLE PART3 ABLATION -->

Source: [component measurements in the main CSV](Result/main_results.csv). Paper exports: [table PNG](Output/table4_component_ablation.png), [LaTeX table](Output/table4_component_ablation.tex).

**Interpretation.** The combined pipeline improves the starting R0, but every component is not beneficial for every scene or metric; removing HAD slightly increases Re10K PSNR. These are single-seed observations, not evidence of statistical significance. The final test ablations characterize the frozen design and do not select a new best configuration from test scores.

## Evidence and reproduction

The final study contains **40 cases**: 20 main-comparison cases plus component cases, with the shared complete-method runs counted once. It includes 25 newly executed controls/ablations and 15 audited historical cases. [Main results](Result/main_results.csv) have 100 stage-level rows; [per-image metrics](Result/per_image_metrics.csv) have 2,660 measurements; [component measurements in the main CSV](Result/main_results.csv) have 25 R2 rows. The `source_run`, `record_origin` and `experiment_run` CSV columns preserve provenance. Detailed plans, completion receipts and logs live outside the repository; report generation needs only the public CSVs and selected images.

<details>
<summary>Part 3 code and commands</summary>

[`run_experiment.py`](run_experiment.py) selects the comparison, ablation or combined suite. [Tools](Tools/README.md) contains the fixed refinement, confidence, rendering and record implementations; [Evaluation](Evaluation/) produces the main/ablation tables, full-frame comparison and workflow. Run from the project root:

```bash
bash Scripts/run.sh part3 --report
bash Scripts/run.sh part3 --prepare-r0 --r0-run tuned --dry-run
bash Scripts/run.sh part3 --suite all --run next_run --r0-run tuned --dry-run
```

`comparison` reports 20 cases and runs three additional course-scene prerequisites to generate their target plans. `ablation` has 25 cases, and `all` deduplicates all required jobs into 40. Test suites cover all five scenes; validation is available only for the three course scenes. New experiments read pretrained weights from project-level `Pretrained/` and R0 from `Checkpoint/Part2/<scene>/tuned/sparse/`. `--prepare-r0` trains missing R0 scenes through the tuned Part 2 implementation; remove `--dry-run` only when starting training. If a matching Part 2 run already supplied the three course R0 scenes, the command verifies and reuses them, then trains the two bonus scenes. Retained states use `Checkpoint/Part3/<scene>/<method>/`: `ours` has `R1/` and `R2/`; the other six methods contain their final native scene files directly. Run IDs and seeds belong to execution records, not checkpoint directory layers.

Target views are computed by [the original tuned selector](Tools/data/targets.py): adjacent registered training cameras, one-third/two-thirds interpolation, at least 0.1 shared geometric support, and uniform subsampling of at most 16 eligible targets. Rotations use SLERP and translations use linear interpolation. The producer repeats selection before each round, using R0 depth for R1 and the producer's updated R1 depth for R2. Training-camera poses remain fixed; changed scene depth can change which targets pass the overlap filter.

The final course study first produced its per-round targets with the HAD/dropout pipeline without ArtiFixer, then shared them with the complete method and component comparisons. Counter and Garden used the complete pipeline as the producer. The scheduler preserves this dependency automatically: producers run first, and other arms use their matching round's generated target IDs and fractions. These execution records are saved under `CV_PROJECT_CACHE/runs/Part3/<run>/`, while Result contains only measured CSVs. Camera matrices are computed from the registered training predictions. The optional third reference is chosen at runtime by maximum visible target coverage, breaking ties by image ID. No held-out RGB or camera enters these decisions.

The retained implementation contains the final tuned recipe and paper comparison/ablation methods. The preliminary mid-point baseline and discarded exploratory variants are not runtime options. Existing tables remain the recorded historical results; restoring the implementation does not constitute a new GPU reproduction or replace those metrics. Source checkouts and runtime environments remain in `CV_PROJECT_CACHE` / `CV_PART3_CACHE`.

The shared [Scripts](../Scripts/) launch the `part3` environment, resolve the `part2` depth worker and the separate `artifixer` teacher environment, and keep HIBS/HAD extensions isolated. See the [root environment guide](../README.md#environment-setup-and-execution) for installation order, path overrides and CPU checks. No subprocess interpreter depends on a hardcoded server username.

</details>
