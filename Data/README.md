# Data: partitions, preprocessing and evaluation protocol

All three Parts use this single image store. The partition rules, reference-camera conventions and scoring protocol are frozen before the reported test comparisons. Seed **42** is used for the retained reconstruction and refinement experiments.

## Dataset membership

| Scene | Role | Original images | Full / Prepared train | Sparse train | Validation | Test | Excluded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Waymo-405841 | Course; Parts 1–3 | 199 | 159 | 20 | 20 | 20 | 0 |
| DL3DV-2 | Course; Parts 1–3 | 306 | 245 | 11 | 30 | 31 | 0 |
| Re10K-1 | Course; Parts 1–3 | 279 | 185 | 10 | 28 | 28 | 38 |
| Counter | Indoor transfer; Parts 1–3 | 240 | 210 | 24 | — | 30 | 0 |
| Garden | Outdoor transfer; Parts 1–3 | 185 | 161 | 19 | — | 24 | 0 |

**Course partitions.** Use the original zero-based sequence rank: ranks with `rank % 10 == 5` form Test, ranks with `rank % 10 == 8` form Validation, and the remainder are nominal training images. This is approximately 80%/10%/10% before content exclusions. Re10K has 38 nominal training images whose decoded RGB exactly duplicates held-out content; these are excluded from training. Duplicate images entirely within the training partition are retained. Held-out IDs are not moved to improve a result.

**Course Sparse inputs.** Select uniformly from the original sequence at stride 10 for Waymo and stride 30 for DL3DV/Re10K, starting at original rank 0. Every selected ID must belong to Full training and the selected RGBs must be distinct; the loader rejects a held-out/excluded collision or duplicate instead of silently replacing it. The original sequence is not renumbered after exclusions. Sparse is a strict subset of Full, and both settings use the same validation and test images. The resulting counts are 20, 11 and 10; they are not percentages recomputed from the reduced Full partition.

**Mip-NeRF 360 partitions and Sparse inputs.** Every eighth lexicographically ordered original image (`rank % 8 == 0`) is Test; all other images are Full training. There is no validation partition or validation-based tuning on these two scenes. Counter uses the supplied official `images_2` representation and Garden uses `images_4`. The Sparse budgets are 24 and 19, approximately one tenth of each original sequence. The final subsets use frozen spatial coverage of the official COLMAP **training-camera** positions and viewing directions, followed by a fixed traversal order. These reference poses assist selection/order only: neither those poses nor supplied 3D points enter reconstruction. Re-sorting the selected filenames would change the experiment.

[The executable data protocol](../Part1/Tools/data/protocol.py) computes memberships and ordered Sparse inputs from the actual Original images. [Content isolation](../Part1/Tools/data/splits.py) detects duplicate RGBs, and [the spatial sampler](../Part2/Tools/data/sampling.py) computes the bonus selections. No hand-maintained image list is required. Each experiment records its actual IDs and hashes with its results so resumed runs can reject changed inputs.

## Image and reference layout

```text
Data/<scene>/
  Original/                    # Supplied RGB files, unchanged bytes
  Prepared/                    # Native-resolution Part 1 representation
    Train/
    Validation/                # Course scenes only
    Test/
  Full/                        # Original-image partition views for Parts 2/3
    Train/
    Validation/                # Course scenes only
    Test/
  Sparse/
    Train/
    Validation/                # Same held-out images as Full
    Test/
  reference_original.json
  reference_prepared.json
```

Full/Sparse are relative-link views of Original. Prepared also links to Original when preprocessing preserves image bytes; only Waymo needs separate rectified images. Counter/Garden have no Validation directory. Excluded Re10K images remain in Original but appear in no active partition.

`reference_original.json` contains native intrinsics, distortion, image dimensions and OpenCV camera-to-world matrices for Original/Full/Sparse. `reference_prepared.json` describes the Prepared representation. Intrinsics are in pixels, with integer pixel centers. Both reference files cover the original camera inventory; a camera record alone never authorizes an excluded image for training.

## Image preprocessing and Waymo correction

| Stage | Images | Processing | Camera intrinsics used for scoring |
| --- | --- | --- | --- |
| Part 1 | Prepared | Native image dimensions; Waymo uses centered calibrated undistortion with valid image support | `reference_prepared.json` |
| Parts 2 and 3 | Original through Full/Sparse membership | RGB conversion; Waymo undistortion preserving the original principal point; Lanczos resize with long edge at most 640 pixels; no crop | Derived from `reference_original.json` using the same resize transform |

The resized intrinsics follow the pixel-center affine: `fx' = sx × fx`, `fy' = sy × fy`, `cx' = sx × (cx + 0.5) − 0.5`, and `cy' = sy × (cy + 0.5) − 0.5`. Training images and scoring references undergo the same preprocessing within each Part. Native Part 1 intrinsics are not substituted into the Part 2/3 renderer.

Waymo's metadata-derived vehicle/camera extrinsic correction has already been applied to the camera-to-world poses stored in **both** reference files. Loaders must not apply it a second time. Image undistortion and this pose-coordinate correction are separate operations. The same corrected reference poses support all three Parts, while the intrinsics match each Part's image representation.

[The reference adapter](../Part1/Tools/data/references.py) computes native and resized camera adapters directly from the two Data reference files. Disposable adapters are generated under ignored `CV_PROJECT_CACHE/part1-runtime/data/`; none is maintained as an input in Tools. The procedural implementation was checked against all five historical scenes for identical image bytes, partition membership/order, K and c2w values.

## Held-out evaluation

1. Reconstruct using only the selected training RGB. Reference poses/intrinsics are not supplied to the RGB-only initializer or i3dgs; calibrated Waymo image preprocessing and the declared Mip-NeRF sampling are the exceptions described above.
2. Match registered **training** cameras to their references and fit one global similarity transform, `x_ref = s R x_model + t`. No validation/test camera participates in this fit.
3. Map each held-out reference camera into the reconstructed coordinate system: its center becomes `Rᵀ (c_ref − t) / s`, and its camera-to-world rotation becomes `Rᵀ R_ref`. Render with that camera and the reference intrinsics/resolution for the processed image.
4. Compare the rendered RGB with the corresponding held-out image. The test photograph is a scoring target, not an image sent to an initializer to estimate a new test pose. There is no test-time pose, exposure or appearance fitting.

Part 1 uses center-based Umeyama alignment, with an orientation-constrained global rotation for near-collinear reference trajectories. Parts 2/3 use their frozen center-based Sim(3) implementation and reject degenerate fits. Part 3 retains the same R0 training poses, alignment and test-camera construction throughout R0/R1/R2. HIBS reconstructs independently, so its alignment is fitted to its own registered training cameras.

## Metrics and interpretation

| Quantity | Direction | Reported meaning |
| --- | --- | --- |
| PSNR (dB) | ↑ | Compute per full held-out image, then take the arithmetic mean of image-level dB values |
| SSIM | ↑ | Mean full-image structural similarity using the Part's frozen implementation |
| LPIPS-VGG | ↓ | Mean learned perceptual distance using the same VGG metric weights |
| ATE | ↓ | Camera-center RMSE after training-only alignment, in that scene's reference units |
| nATE (%) | ↓ | Part 1 ATE divided by the reference training-trajectory RMS radius, multiplied by 100 |
| Rotation error (°) | ↓ | Mean registered-training camera rotation error after alignment |
| Registration rate | ↑ | Registered input cameras divided by input image count |
| Initialization / total time | ↓ | Recorded wall-clock costs under the explicitly stated scope of each Part |
| Peak GPU memory | ↓ | Recorded peak allocated GPU memory under that experiment's measurement scope |

ATE and rotation error describe registered training-camera estimates; held-out camera pose accuracy is not independently predicted in this protocol. All reported image-quality means use the **entire** selected held-out set. Do not convert pooled pixel MSE into a substitute for mean per-image PSNR. Validation selects numerical configurations on the course scenes; test data is used for frozen final reporting and component comparisons.

Part 1 uses native resolution: its course results retain the original RTX A6000 measurements, while Counter/Garden were freshly trained and evaluated at 3k on RTX 4090. Parts 2/3 use the 640-pixel cap; Part 3 costs also reflect retained historical/cache conditions. SSIM implementations and timing scopes differ between Parts. Compare matched methods **within** each protocol; do not present cross-Part PSNR or timing as an identical-resolution, identical-hardware benchmark. Reference units are not automatically meters and cannot be averaged across unrelated scenes.

**Qualitative selection.** All methods within a comparison use the same predetermined camera, independent of scores. Part 1's five-scene 3k comparison and Part 3 use the middle sorted test ID, taking the earlier middle for an even count. Part 2 uses the test frame nearest the original sequence midpoint, with the earlier frame breaking ties; its exact ID is retained in `main_results.csv:preview_image_id`. These rules coincide on the course scenes and Garden, but Part 2 displays Counter `DSCF5977` while Parts 1 and 3 display `DSCF5969`. Figures show full frames without enlarged-detail panels, and no displayed frame substitutes for full-test-set means. Part 2 retains fixed previews for each completed baseline/tuned Full/Sparse case and scores every held-out image.

<details>
<summary>Prepare or verify the shared Data tree</summary>

Place the supplied RGB bytes in Original and retain both reference JSONs. Run from the project root:

```bash
python -m Part1.Tools.data.layout
python -m Part1.Tools.data.course
python -m Part1.Tools.data.layout --verify
```

These commands recreate partition links, prepare native images and verify integrity. They do not train a model or change the frozen split. Images and derived adapters stay local; native camera JSONs and executable policy code can be versioned.

</details>
