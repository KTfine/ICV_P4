# Part 2: integrated i3dgs under Full and Sparse inputs

## Research question and implementation

Can an integrated camera-estimation and Gaussian-reconstruction method benefit from numerical tuning, and what remains difficult when only a small training subset is available? Native **i3dgs** estimates cameras and grows/optimizes its Gaussian scene incrementally from ordered RGB images.

We compare the original numerical baseline with the validation-selected tuned configuration. The original course measurements use runs 100/101; Counter and Garden use baseline run 102 and tuned run 103 as transfer tests with the same frozen presets and existing spatially selected Sparse inputs. Each scene is evaluated in **both Full and Sparse**. Counter/Garden use no validation set and receive no parameter tuning. The keyframe-selection and initialization algorithms are the native ones. Full/Sparse use identical parameters within a preset, seed 42 and identical held-out views under the [shared data protocol](../Data/README.md).

The retained tuning changes optimization budgets and numerical settings, including stronger bootstrap optimization, more incremental Gaussian updates and a final fine-tuning phase. The exact recipes are in [the preset configuration](Tools/configs/settings.py). No keyframe replacement, backfill or non-keyframe replay method is included in this paper comparison.

![Part 2 workflow: paired Full/Sparse i3dgs reconstruction and held-out comparison](Output/part2_pipeline.png)

[Vector PDF](Output/part2_pipeline.pdf). Each Full/Sparse input and baseline/tuned preset runs independently through native i3dgs. The single return arrow denotes incremental processing; final fine-tuning is used only by the tuned preset. Test rendering follows the shared training-only alignment protocol. Icons are schematic; the figure has no embedded title.

## Qualitative comparison

Each plate uses the same fixed test view nearest the original sequence midpoint for each dataset, read from the CSV's `preview_image_id`. Columns follow Waymo, DL3DV, Re10K, Counter and Garden; rows are reference, Full reconstruction and Sparse reconstruction. Baseline and tuned figures use the same cameras and full frames.

**Original baseline**

![Baseline i3dgs reference, Full and Sparse reconstructions](Output/part2_baseline_render_comparison.png)

**Validation-selected tuning**

![Tuned i3dgs reference, Full and Sparse reconstructions](Output/part2_tuned_render_comparison.png)

## Table 2a — Full reconstruction

All image-quality values are full-test-set means. Bold compares baseline/tuned within a scene; the delta row is **tuned minus baseline**. Positive PSNR/SSIM deltas and negative LPIPS/ATE deltas indicate improvement. Time is the recorded experiment cost.

<!-- BEGIN TABLE PART2 FULL -->

| Scene | Parameters | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | ATE ↓ | Init. (s) ↓ | Total (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Waymo | Baseline | 18.511 | 0.6254 | 0.4978 | 0.7122 | **17.700** | **28.175** |
| Waymo | Tuned | **22.077** | **0.7161** | **0.3333** | **0.2394** | 18.270 | 45.586 |
| Waymo | Δ Tuned − Baseline | +3.566 | +0.0907 | -0.1645 | -0.4728 | +0.570 | +17.412 |
| DL3DV | Baseline | 21.212 | 0.6730 | 0.3533 | 0.0167 | **18.706** | **24.702** |
| DL3DV | Tuned | **25.599** | **0.8290** | **0.1804** | **0.0035** | 19.294 | 32.593 |
| DL3DV | Δ Tuned − Baseline | +4.386 | +0.1560 | -0.1728 | -0.0132 | +0.588 | +7.891 |
| Re10K | Baseline | 17.179 | 0.6495 | 0.3851 | **0.0051** | **20.161** | **21.669** |
| Re10K | Tuned | **18.554** | **0.6906** | **0.2130** | 0.0071 | 20.707 | 23.757 |
| Re10K | Δ Tuned − Baseline | +1.374 | +0.0411 | -0.1721 | +0.0019 | +0.546 | +2.088 |
| Counter | Baseline | **23.040** | **0.6889** | 0.2526 | **0.0093** | 17.049 | **51.186** |
| Counter | Tuned | 22.217 | 0.6402 | **0.2286** | 0.0103 | **16.198** | 130.342 |
| Counter | Δ Tuned − Baseline | -0.823 | -0.0487 | -0.0240 | +0.0010 | -0.852 | +79.156 |
| Garden | Baseline | 24.346 | 0.7404 | 0.2240 | 0.0057 | **15.263** | **50.619** |
| Garden | Tuned | **26.165** | **0.8217** | **0.1546** | **0.0040** | 15.926 | 132.786 |
| Garden | Δ Tuned − Baseline | +1.819 | +0.0812 | -0.0694 | -0.0017 | +0.663 | +82.166 |

<!-- END TABLE PART2 FULL -->

Source: [measured main results](Result/main_results.csv), filtered to Full; deltas are calculated by Evaluation. Paper exports: [PNG](Output/table2_full.png), [LaTeX](Output/table2_full.tex).

## Table 2b — Sparse reconstruction

<!-- BEGIN TABLE PART2 SPARSE -->

| Scene | Parameters | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | ATE ↓ | Init. (s) ↓ | Total (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Waymo | Baseline | 18.219 | 0.6129 | 0.5135 | 0.4419 | **17.425** | **20.143** |
| Waymo | Tuned | **21.121** | **0.6815** | **0.3926** | **0.2678** | 18.130 | 35.946 |
| Waymo | Δ Tuned − Baseline | +2.902 | +0.0686 | -0.1209 | -0.1740 | +0.706 | +15.802 |
| DL3DV | Baseline | 21.537 | **0.7227** | 0.3916 | 0.0260 | **17.446** | **19.720** |
| DL3DV | Tuned | **22.038** | 0.7072 | **0.2845** | **0.0258** | 17.924 | 22.314 |
| DL3DV | Δ Tuned − Baseline | +0.501 | -0.0155 | -0.1070 | -0.0002 | +0.478 | +2.593 |
| Re10K | Baseline | 14.160 | 0.4793 | 0.4482 | **0.0048** | **17.715** | **19.208** |
| Re10K | Tuned | **18.917** | **0.7262** | **0.2196** | 0.0057 | 18.843 | 21.054 |
| Re10K | Δ Tuned − Baseline | +4.757 | +0.2470 | -0.2286 | +0.0010 | +1.128 | +1.846 |
| Counter | Baseline | 18.217 | 0.5321 | 0.4733 | 0.0269 | **15.842** | **21.406** |
| Counter | Tuned | **19.885** | **0.5873** | **0.3922** | **0.0138** | 16.249 | 34.521 |
| Counter | Δ Tuned − Baseline | +1.668 | +0.0552 | -0.0812 | -0.0131 | +0.407 | +13.114 |
| Garden | Baseline | 19.317 | 0.4182 | 0.4534 | **0.0102** | **15.323** | **19.749** |
| Garden | Tuned | **19.682** | **0.5261** | **0.3544** | 0.0160 | 15.796 | 29.585 |
| Garden | Δ Tuned − Baseline | +0.365 | +0.1078 | -0.0989 | +0.0058 | +0.473 | +9.836 |

<!-- END TABLE PART2 SPARSE -->

Source: [measured main results](Result/main_results.csv), filtered to Sparse; deltas are calculated by Evaluation. Paper exports: [PNG](Output/table2_sparse.png), [LaTeX](Output/table2_sparse.tex).

**Finding.** Tuning improves test PSNR in all six course settings and three of four transfer settings. Counter Full drops from 23.040 to 22.217 dB, while its Sparse case improves from 18.217 to 19.885 dB. Garden improves from 24.346 to 26.165 dB in Full and 19.317 to 19.682 dB in Sparse. These test results are retained without further tuning. Full has higher tuned PSNR on Waymo, DL3DV, Counter and Garden, while Re10K still favors Sparse. More RGB inputs and larger optimization budgets therefore do not guarantee better reconstruction: the estimated geometry and views actually registered/optimized also matter.

## Recorded evidence and connection to Part 3

[Main results](Result/main_results.csv) preserve all 20 aggregates, including registration, camera errors, timing and memory. Evaluation calculates Full/Sparse differences directly from those rows. [Per-image metrics](Result/per_image_metrics.csv) contain 532 image-level scores. The 20 fixed midpoint renders are saved in `Output/Images/<dataset>/`; missing non-preview render files are not represented as available images. The original three-scene measurements are unchanged, and the eight new cases were measured on an RTX 4090.

The historical Part 3 study used the tuned Sparse recipe and its frozen selections for R0. It retains its original measured R0 states; the new Counter/Garden runs are independent repeats and do not replace Part 3's existing measurements. For a new complete experiment, train all five scenes under one tuned Part 2 run ID and pass that ID to Part 3 with `--r0-run`. No additional images or reference-camera supervision are introduced at this handoff.

<details>
<summary>Part 2 code and commands</summary>

[`run_experiment.py`](run_experiment.py) chooses baseline/tuned, evaluation split, GPU and output switches. [Tools](Tools/README.md) separates the native model, dataset loader, runtime, metrics and records; [Evaluation](Evaluation/) generates the tables and figures. Run from the project root:

```bash
bash Scripts/run.sh part2 --report                 # Rebuild retained results and figures
bash Scripts/run.sh part2 --preset baseline --datasets all --dry-run
bash Scripts/run.sh part2 --preset tuned --datasets all --dry-run
```

A new training run schedules all five scenes in Full and Sparse by default; `--datasets course` or `--datasets bonus` explicitly limits its scope while retaining the paired settings. Numerical selection uses validation; the reported test comparisons use the frozen recipes. The pinned i3dgs source and configured CUDA/PyTorch environment are required for training; source/runtime caches stay in `CV_PROJECT_CACHE`. New trained scenes are saved in `Checkpoint/Part2/<run>/<full|sparse>/<scene>/model/`, and downloaded weights are read from `Pretrained/`. The tuned final state is `model/40/`; its automatically saved `training.json` lets Part 3 load it without a cache-path lookup.

The `part2` environment is selected by the shared [Scripts](../Scripts/) entry points. Installation, existing-environment overrides and read-only checks are documented in the [root environment guide](../README.md#environment-setup-and-execution).

</details>

`Result/` contains only measured aggregate and per-image CSVs. `--report` reads these CSVs directly. Execution metadata and logs live in `CV_PROJECT_CACHE/runs/Part2/<run>/`; publication images live in `Output/Images/<dataset>/` with preset, Full/Sparse and image ID in the filename. Backfill runs merge new scene rows into the existing CSVs instead of replacing the course results.
