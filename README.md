# RGB-only 3D Reconstruction and Sparse-view Refinement

[Introduction](#project-introduction) · [Data](#data) · [Part 1](#part1) · [Part 2](#part2) · [Part 3](#part3)

## Project introduction

This project studies novel-view synthesis from unposed RGB images: given several photographs of a scene, estimate its cameras, reconstruct a 3D Gaussian representation, and render viewpoints that were not used for training. We investigate how initialization, integrated reconstruction, and generated-view supervision influence reconstruction quality when the available images become sparse.

The study follows three connected stages:

1. **Part 1 — Initialization and conventional 3DGS.** Compare COLMAP, VGGT, VGGT-Omega and DA3 as camera/point initializers under a shared Gaussian Splatting optimizer. This establishes the relationship between estimated geometry and rendered quality.
2. **Part 2 — Integrated reconstruction with i3dgs.** Compare the native baseline and a validation-selected numerical configuration using Full and Sparse inputs. This establishes the tuned Sparse reconstruction used as R0 in Part 3.
3. **Part 3 — Controlled Sparse refinement.** Combine GeoQuery restoration, BRPO-style confidence masks, HAD selection, Gaussian dropout and fixed-weight ArtiFixer fusion. Compare the complete method with unchanged R0, matched real-image-only updates, an official HIBS-component integration, and component ablations.

The course experiments use Waymo-405841, DL3DV-2 and Re10K-1. Counter (indoor) and Garden (outdoor) from Mip-NeRF 360 provide additional 3k Full reconstruction tests in Part 1, Full/Sparse transfer tests in Part 2 and Sparse refinement tests in Part 3. Reconstruction receives training RGB; reference cameras are reserved for evaluation, with an explicitly declared exception for selecting the Mip-NeRF 360 training subset. The local assignment file `Description.pdf` defines the course task.

The main question is whether generated-view supervision improves the tuned Sparse reconstruction beyond merely spending more optimization steps on the available real images. In the retained seed-42 experiments, the complete R2 pipeline improves test PSNR over R0 on all five scenes. The per-scene tables below also show component trade-offs and the cost of refinement; this is a controlled local study, not a universal SOTA claim.

### Repository organization

```text
Project/
  Data/                         # Shared images, partitions and reference cameras
  Checkpoint/                   # Retained Gaussian scenes; binary payloads use Git LFS
  Pretrained/                   # Downloaded pretrained weights; ignored by Git
  Scripts/                      # Shared environment setup, checks and launchers
  Part1/                        # Initializers followed by conventional 3DGS
  Part2/                        # Native baseline/tuned i3dgs, Full versus Sparse
  Part3/                        # Sparse refinement, controls and ablations
    Tools/                      # configs, data, models, execution, metrics, records
    Evaluation/                 # Table and figure generators
    Result/                     # Measured aggregate/per-image CSVs and observations
    Output/                     # Paper tables, figures and local rendering assets
    run_experiment.py           # Experiment entry point (present in each Part)
    README.md                   # Part-specific explanation and paper results
  Description.pdf
  THIRD_PARTY.md                # Model, software and dataset attribution for all Parts
  requirements.txt              # Sectioned dependency catalog for separate environments
  README.md                     # Introduction followed by the assembled study
```

Each Part uses the same code organization. [Part 1 Tools](Part1/Tools/README.md), [Part 2 Tools](Part2/Tools/README.md) and [Part 3 Tools](Part3/Tools/README.md) document the implementation. All Parts read the single `Data` directory. [Third-party attribution](THIRD_PARTY.md) records the models, rendering components, shared software and datasets used by all three Parts.

### Environment setup and execution

All shell entry points live in [Scripts](Scripts/). The Python `run_experiment.py` files remain the configuration/coordinator interfaces for their respective Parts.

| File | Purpose |
| --- | --- |
| [environment.sh](Scripts/environment.sh) | Select an environment, CUDA toolkit, cache paths and worker interpreters |
| [install.sh](Scripts/install.sh) | Create a dedicated Python environment if missing; install dependencies, pinned sources and native extensions |
| [check.sh](Scripts/check.sh) | Run CPU package/import/source checks; optionally check weight-file presence |
| [run.sh](Scripts/run.sh) | Select the matching environment and forward arguments to a Part's experiment interface |
| [check_environment.py](Scripts/check_environment.py) | Implement the checks and verify retained source exports |
| [dependencies.py](Scripts/dependencies.py) | Extract dependency sections and supply version pins to environment checks |
| [pretrained.sh](Scripts/pretrained.sh) / [pretrained.py](Scripts/pretrained.py) | Download or verify official weights at their fixed Pretrained paths |

All dependency specifications live in the root [requirements.txt](requirements.txt):

| Section | Installed into / purpose |
| --- | --- |
| `[build]` | Common installer tools |
| `[part1]` | Part 1 initialization and conventional 3DGS environment |
| `[part2]` | Part 2 i3dgs environment; also the base stack for Part 3 |
| `[part3]` | Main refinement environment; GeoQuery-compatible additions and overrides after the Part 2 base stack |
| `[part3-had]` | HAD dependency overlay, installed with `--no-deps` into `CV_PART3_CACHE/had_dependencies` |
| `[part3-artifixer]` | Separate ArtiFixer/DepthPro environment |
| `[part3-hibs]` | HIBS/PPISP native-extension build notes; uses the Part 3 environment |

This is a **sectioned catalog**, not a single-environment pip requirements file. Use `Scripts/install.sh` rather than `pip install -r requirements.txt`: the installer exports only its selected sections to temporary flat requirements files and removes them on exit. Part 3 deliberately overrides Part 2's Hugging Face Hub version; ArtiFixer's different Torch/Diffusers/Transformers versions stay in its own environment. To inspect a section without installing anything, run `python3 Scripts/dependencies.py part3-artifixer`.

The scripts target Linux with Bash. Installation requires Python 3.12 (Part 1 also supports Python 3.11), Git, a C++ compiler and an existing CUDA toolkit; they do not install a system GPU driver. Existing Conda prefixes and Python virtual environments are both supported. Each profile is isolated:

| Profile | PyTorch / CUDA build | Default environment prefix under `CV_PROJECT_CACHE` |
| --- | --- | --- |
| `part1` | 2.6.0 / CUDA 12.4 | `envs/part1` |
| `part2` | 2.7.1 / CUDA 12.8 | `envs/i3dgs` |
| `part3` | 2.7.1 / CUDA 12.8, GeoQuery and HAD dependencies | `envs/part3` |
| `artifixer` | 2.11.0 / CUDA 12.8, separate video teacher | `envs/artifixer` |

`CV_PROJECT_CACHE` defaults to `~/.cache/cv-project4`; `CV_PART3_CACHE` defaults to its `part3/` subdirectory. These are runtime/source caches outside Data. Set `CV_PART1_ENV`, `CV_PART2_ENV`, `CV_PART3_ENV` and `CV_ARTIFIXER_ENV` to absolute prefixes to reuse existing environments. Part3 calls Part2's Python for depth estimation and ArtiFixer's Python for teacher inference. They are resolved from those same prefixes; `CV_I3DGS_PYTHON` and `CV_ARTIFIXER_PYTHON` can explicitly override the individual workers. Keep the four environment prefixes distinct.

On glibc 2.41 or newer, the installer applies the [CUDA math-declaration compatibility fix](https://forums.developer.nvidia.com/t/error-exception-specification-is-incompatible-for-cospi-sinpi-cospif-sinpif-with-glibc-2-41/323591) through `Scripts/cuda_compat.py`. This only edits a private toolkit inside `CV_PROJECT_CACHE`, with the original header backed up; system/shared toolkits are never patched. It changes declaration compatibility, not the reconstruction kernels or numerical settings.

For a fresh setup, first set `CV_CUDA124_HOME` and `CV_CUDA128_HOME` if the toolkits are not at `$CV_PROJECT_CACHE/cuda-12.4` and `$CV_PROJECT_CACHE/cuda-12.8`. `CV_SETUP_PYTHON` selects the Python executable used to create virtual environments (3.12 by default; 3.11 is also supported for Part 1). `CV_CUDA_ARCH_LIST` overrides the build architecture (defaults: `8.6` for Part1, `8.9` for the other profiles); `CV_BUILD_JOBS` controls parallel compilation. Then inspect the installation plans or execute them:

```bash
bash Scripts/install.sh part1 --dry-run
bash Scripts/install.sh part2 --dry-run
bash Scripts/install.sh part3 --dry-run
bash Scripts/install.sh artifixer --dry-run

# Remove --dry-run to install. Install Part2 before Part3.
# Install ArtiFixer separately before running the complete Part3 pipeline.
```

The installer pins the official source versions and builds the renderer extensions. HAD dependencies and HIBS extensions stay in isolated cache directories. It preserves existing source exports only when their source manifest verifies the requested revision; it refuses to overwrite an unversioned export. An already working environment does not need reinstallation. Use a separate `CV_PROJECT_CACHE` for a clean setup when old exported source trees are present. No model weights are downloaded, no datasets are changed, and no experiments are launched by installation.

Check existing environments before a run:

```bash
bash Scripts/check.sh part1
bash Scripts/check.sh part2
bash Scripts/check.sh artifixer
bash Scripts/check.sh part3             # Also checks the Part2 and ArtiFixer workers
bash Scripts/check.sh part3 --weights   # Additionally checks required weight-file presence
```

These checks hide all GPUs and use temporary import caches. Passing them verifies imports and paths, not GPU training or model accuracy. Git tracks the retained `Checkpoint/` scenes through Git LFS and only the placeholder in `Pretrained/`; use the download command below to supply pretrained model assets. ArtiFixer's official source and camera helper can be redirected with `CV_ARTIFIXER_SOURCE` and `CV_ARTIFIXER_CAMERA_SOURCE`.

Use the common launcher from the project root; it also works from another directory when invoked by absolute path:

```bash
bash Scripts/run.sh part1 --dry-run
bash Scripts/run.sh part2 --preset tuned --dry-run
bash Scripts/run.sh part3 --suite all --run paper_2 --r0-run tuned --dry-run
bash Scripts/run.sh part3 --prepare-r0 --r0-run tuned --dry-run
```

Remove `--dry-run` to execute the selected operation after supplying its data and model assets. Arguments are passed unchanged to the matching `run_experiment.py`; `--help` after the Part name shows its options. GPU selection/locking stays inside the Python coordinators, so the shell does not acquire a second GPU lock. To use the Python interface directly, first run `source Scripts/environment.sh part3` (or the other required profile) in the current shell. Switching profiles explicitly resets CUDA and compiled-extension paths to the selected runtime.

### Reproduce the complete workflow

Install the selected profiles using the environment commands above, then download the corresponding official weights. The downloader uses Python's standard library, checks pinned SHA-256/Git identities and writes only under `Pretrained/`.

```bash
bash Scripts/pretrained.sh part1 --list       # Inspect destinations without downloading
bash Scripts/pretrained.sh part1             # Four-initializer and metric weights
bash Scripts/pretrained.sh part2             # i3dgs and metric weights
bash Scripts/pretrained.sh part3             # Part2 assets plus all Part3 teachers
bash Scripts/pretrained.sh part2 --check      # Verify the downloaded bytes
```

`--reuse-cache /absolute/cache/path` copies only checksum-matching existing assets; `--direct` bypasses environment proxy settings. For gated upstream weights, accept the model provider's terms and set `HF_TOKEN`, or place the authorized file at the documented destination. The downloader never changes an asset's required hash to accept a different model. Its download manifest stays with the local weights in `Pretrained/`, outside Result.

Prepare the supplied images and the two camera-reference files under `Data/<scene>/`. The course image files are supplied separately; model downloads do not create or substitute dataset images. With an installed environment selected:

```bash
source Scripts/environment.sh part2
python -B -m Part1.Tools.data.layout
python -B -m Part1.Tools.data.course
python -B -m Part1.Tools.data.layout --verify
```

Run the frozen experiments on an idle GPU. The Part2 run IDs below are examples for a fresh checkout; choose unused IDs if they already exist. Each preset covers every selected scene in both Full and Sparse. The tuned run supplies the Sparse R0 checkpoints for Part3.

```bash
bash Scripts/run.sh part1 --run paper_2 --stage prepare
bash Scripts/run.sh part1 --run paper_2 --stage all --gpu auto
bash Scripts/run.sh part2 --preset baseline --datasets all --round 200 --gpu 1
bash Scripts/run.sh part2 --preset tuned --datasets all --round 201 --gpu 1
bash Scripts/run.sh part3 --suite all --run paper_2 --r0-run 201 --gpu auto
```

Part2 supports `--datasets course` and `--datasets bonus` for explicitly scoped runs; both always pair Full and Sparse. Validation is available only with `--datasets course`. `--prepare-r0 --r0-run N` can build missing tuned Sparse scenes without a new Full experiment. `--resume` reuses completed stages only when their private execution records, configuration and source checks agree.

Completed runs merge measured cases into the existing `PartN/Result/*.csv`: unrelated datasets remain intact. A new run replaces the active rows for the same scene/method/preset/split/seed; its run ID remains in the CSV, and the full execution record remains in the external cache. Each test mean covers all held-out images, including images not retained as publication previews.

Reconstruction images live in `PartN/Output/Images/<dataset>/`. Part2 filenames are `baseline__full__<image_id>.png`, `baseline__sparse__<image_id>.png`, and the corresponding `tuned__...` names. A fixed midpoint preview is retained by default; `saving.all_rendered_images` in its experiment interface retains every scored render when enabled. The per-image CSV records image availability explicitly.

Figures and tables can be regenerated from the public CSVs and retained images without any checkpoint, weight, private JSON record or GPU:

```bash
bash Scripts/run.sh part1 --report
bash Scripts/run.sh part2 --report
bash Scripts/run.sh part3 --report
python -B -m Part1.Evaluation.project_readme --check
```

Result contains measured aggregate/per-image CSVs and convergence or checkpoint-verification observations where applicable. Full/Sparse differences and component comparison tables are calculated by Evaluation from the main CSV rather than duplicated as additional Result CSVs. Configuration differences are documented in code/README rather than stored as a second Result configuration table. Evaluation modules produce figures and PNG/LaTeX tables in Output; numerical reporting does not require archived experiment caches.

### Model storage

Install Git LFS before cloning the repository. In an existing clone, download the retained model payloads with:

```bash
git lfs install
git lfs pull
```

All new model readers and writers share `Part1/Tools/configs/paths.py`. `Checkpoint/` stores trained scenes and their native metadata; `Pretrained/` stores downloaded weights. Checkpoint metadata is versioned directly, and `.ply`, `.npz` and `.pt` payloads use Git LFS. `Pretrained/` remains ignored except for its placeholder. The retained set contains 80 scenes: 20 Part 1 3k states, 20 Part 2 baseline/tuned Full/Sparse states, and 40 Part 3 states (real-only R2, HIBS, complete R1/R2, and four ablation R2 states per scene). Part 2 Tuned Sparse is the shared historical R0; Part 3 defaults to `--r0-run tuned`.

```text
Checkpoint/
  Part1/<scene>/<initializer>/             # 3k Gaussian scene and camera/model metadata
  Part2/<scene>/{tuned,baseline}/{full,sparse}/
  Part3/<scene>/ours/{R1,R2}/
  Part3/<scene>/<other_method>/            # Final scene: R2 or HIBS
Pretrained/
  VGGT-1B/                                 # model.safetensors
  VGGT-Omega/                              # vggt_omega_1b_416_reproduce.pt
  DA3-GIANT-1.1/                            # Part 1 Hugging Face model directory
  DA3-BASE/                                # i3dgs and Part 3 depth model
  MegaLoc/                                 # config.json and model.safetensors
  Depth-Anything-V2/                       # depth_anything_v2_vits.pth
  XFeat/                                   # xfeat.pt and xfeat-lighterglue.pt
  GeoQuery/                                # geoquery_window_size3_down1.pkl
  MASt3R/                                  # Hugging Face model directory
  HAD/                                     # ckpt_0000000000010000.pt
  ArtiFixer/                               # artifixer-1.3b.pt
  Wan2.1-T2V-1.3B-Diffusers/                # ArtiFixer base model
  DepthPro/                                # Training-only metric depth teacher
  sd-turbo/                                # GeoQuery base model
  torch/hub/checkpoints/                   # Shared vgg16-397923af.pth
  huggingface/                             # Any library-managed Hugging Face downloads
```

Official source checkouts, environments and disposable execution caches use `CV_PROJECT_CACHE` / `CV_PART3_CACHE`; Part 1 uses `CV_PROJECT_CACHE/part1-runtime`. Tools keeps code and documentation; dependency specifications and third-party attribution live at the project root. Split and target-selection rules execute in Python. Result contains CSVs only; requests, JSON metadata, logs and resumable run state live in `CV_PROJECT_CACHE/runs/PartN/<run>/`. Disposable camera adapters use `CV_PROJECT_CACHE/part1-runtime/data/`. Native camera metadata and Part 2 `training.json` stay beside each retained scene so it can be loaded without a separate path manifest.

<details>
<summary>Maintain this continuous README without copying sections manually</summary>

Edit the introduction above the generated-section marker in this file. Edit the Data and Part sections in their respective folder's `README.md`. Generated table blocks are read from the final `Result/*.csv` files. Then run from the project root:

```bash
python -m Part1.Evaluation.project_readme
python -m Part1.Evaluation.project_readme --check
```

The builder updates the Markdown tables, joins Data → Part 1 → Part 2 → Part 3, and rebases image/file links for the root page. It needs only Python's standard library and starts no experiments. Commit the section sources and the generated root README together. The report-export commands in each Part also refresh this view.

GitHub renders the assembled root README as one continuous document. It does not natively include another Markdown file's contents, so the assembled text must be stored here; only the section sources require manual maintenance. See [GitHub's include discussion](https://github.com/github/markup/issues/346).

The selected paper PNGs and LaTeX tables are allowed into Git so the README images can display. Raw images, model weights, video, per-frame rendering directories and other local outputs remain ignored.

</details>

<!-- BEGIN GENERATED SECTIONS -->

<a id="data"></a>

## Data: partitions, preprocessing and evaluation protocol

All three Parts use this single image store. The partition rules, reference-camera conventions and scoring protocol are frozen before the reported test comparisons. Seed **42** is used for the retained reconstruction and refinement experiments.

### Dataset membership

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

[The executable data protocol](Part1/Tools/data/protocol.py) computes memberships and ordered Sparse inputs from the actual Original images. [Content isolation](Part1/Tools/data/splits.py) detects duplicate RGBs, and [the spatial sampler](Part2/Tools/data/sampling.py) computes the bonus selections. No hand-maintained image list is required. Each experiment records its actual IDs and hashes with its results so resumed runs can reject changed inputs.

### Image and reference layout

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

### Image preprocessing and Waymo correction

| Stage | Images | Processing | Camera intrinsics used for scoring |
| --- | --- | --- | --- |
| Part 1 | Prepared | Native image dimensions; Waymo uses centered calibrated undistortion with valid image support | `reference_prepared.json` |
| Parts 2 and 3 | Original through Full/Sparse membership | RGB conversion; Waymo undistortion preserving the original principal point; Lanczos resize with long edge at most 640 pixels; no crop | Derived from `reference_original.json` using the same resize transform |

The resized intrinsics follow the pixel-center affine: `fx' = sx × fx`, `fy' = sy × fy`, `cx' = sx × (cx + 0.5) − 0.5`, and `cy' = sy × (cy + 0.5) − 0.5`. Training images and scoring references undergo the same preprocessing within each Part. Native Part 1 intrinsics are not substituted into the Part 2/3 renderer.

Waymo's metadata-derived vehicle/camera extrinsic correction has already been applied to the camera-to-world poses stored in **both** reference files. Loaders must not apply it a second time. Image undistortion and this pose-coordinate correction are separate operations. The same corrected reference poses support all three Parts, while the intrinsics match each Part's image representation.

[The reference adapter](Part1/Tools/data/references.py) computes native and resized camera adapters directly from the two Data reference files. Disposable adapters are generated under ignored `CV_PROJECT_CACHE/part1-runtime/data/`; none is maintained as an input in Tools. The procedural implementation was checked against all five historical scenes for identical image bytes, partition membership/order, K and c2w values.

### Held-out evaluation

1. Reconstruct using only the selected training RGB. Reference poses/intrinsics are not supplied to the RGB-only initializer or i3dgs; calibrated Waymo image preprocessing and the declared Mip-NeRF sampling are the exceptions described above.
2. Match registered **training** cameras to their references and fit one global similarity transform, `x_ref = s R x_model + t`. No validation/test camera participates in this fit.
3. Map each held-out reference camera into the reconstructed coordinate system: its center becomes `Rᵀ (c_ref − t) / s`, and its camera-to-world rotation becomes `Rᵀ R_ref`. Render with that camera and the reference intrinsics/resolution for the processed image.
4. Compare the rendered RGB with the corresponding held-out image. The test photograph is a scoring target, not an image sent to an initializer to estimate a new test pose. There is no test-time pose, exposure or appearance fitting.

Part 1 uses center-based Umeyama alignment, with an orientation-constrained global rotation for near-collinear reference trajectories. Parts 2/3 use their frozen center-based Sim(3) implementation and reject degenerate fits. Part 3 retains the same R0 training poses, alignment and test-camera construction throughout R0/R1/R2. HIBS reconstructs independently, so its alignment is fitted to its own registered training cameras.

### Metrics and interpretation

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

---

<a id="part1"></a>

## Part 1: camera initialization followed by conventional 3DGS

### Research question and implementation

How much does the quality of image-estimated cameras and points affect Gaussian reconstruction? We compare **COLMAP, VGGT, VGGT-Omega and DA3** on the same Full training images from Waymo, DL3DV, Re10K, Counter and Garden. Each initializer exports cameras and an initial point cloud to the same conventional 3D Gaussian Splatting optimizer. References are used only under the shared [data and evaluation protocol](#data).

COLMAP uses feature matching, triangulation and bundle adjustment. VGGT and VGGT-Omega predict cameras and dense geometry, which are converted to the common export format. VGGT-Omega uses the 1B-416 Reproduction checkpoint with balanced 416 preprocessing; this is not the original self-supervised checkpoint. DA3 uses its official GIANT ray-pose prediction. Neural initialization uses the frozen confidence filtering and 100,000-point cap. Initializer variants assisted by reference intrinsics are excluded from this comparison.

All **20 cases** use seed 42 and are compared at **3,000 steps**. The three course scenes retain the 3k states from their original 15k trajectories, with validation at 1k/3k/5k/7k/9k/11k/13k/15k. Counter and Garden were freshly trained to the exact 3k save on the same optimizer trajectory: the 15k optimizer configuration, original 30k position-learning-rate schedule and density-control schedule remain unchanged. Counter/Garden have no validation set. The separate convergence figure covers the course scenes only.

![Part 1 workflow: RGB initialization, common Gaussian optimization and held-out rendering](Part1/Output/part1_pipeline.png)

Each initializer is run independently, followed by the same fixed-camera 3DGS optimization. Test cameras are transformed using training-only alignment. The title-free figure retains only the main data flow; image, camera and Gaussian icons are schematic.

### Qualitative comparison

Columns are Waymo, DL3DV, Re10K, Counter and Garden. Rows show the reference image followed by COLMAP, VGGT, VGGT-Omega and DA3 reconstructions at the same fixed middle test view. All frames are complete images; there are no local enlargement panels.

![Part 1 reference and four-initializer rendering comparison](Part1/Output/initialization_comparison.png)

Every displayed reconstruction is a native 3k render. Counter uses test view `DSCF5969` and Garden uses `DSC08044`, selected by the same fixed middle-test-view rule as the course scenes. Raw renders follow `Output/Images/<scene>/<initializer>/<image_id>_render.png`.

### Table 1 — Initialization, rendering quality and cost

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

Source: [main results](Part1/Result/main_results.csv). Paper exports: [table PNG](Part1/Output/table1_initialization.png) and [LaTeX table](Part1/Output/table1_initialization.tex).

**Finding.** No initializer wins every scene. DA3 gives the highest test PSNR on Waymo, COLMAP on DL3DV, Counter and Garden, and VGGT-Omega on Re10K. Camera and image-quality measures should be considered together; a single initializer ranking does not describe every scene.

### Early validation progress

The figure uses the group's separate dense early-training diagnostic, with the same initializations, splits, seed and optimization schedules as the main study. The original data are available at [commit 147ab27, early3k/validation.csv](https://github.com/KTfine/ICV_P4/blob/147ab27d92bd90fb69f2bfe8ef4e966bfe61cbf8/part1/results/early3k/validation.csv). `Result/convergence.csv` preserves all 213 observations; the project and paper exporters select the 156 measurements on the 200-step grid through 3k. Each marker is a recorded validation-set mean. The horizontal axis begins at zero, but no zero-step value is available or inferred.

Ten runs reach 3k. The Re10K VGGT and DA3 diagnostic runs stop at 600 and 700 steps, respectively; on the 200-step plotting grid both end at the last available 600-step sample. Missing points are left blank. These are separate early-training repeats, so their endpoints are not substituted for the retained 3k test comparison or joined to the old 15k trajectories. Counter and Garden have no validation observations.

![Validation PSNR over optimization steps for the four initializers](Part1/Output/convergence.png)

Source: [validation observations](Part1/Result/convergence.csv). Scene labels sit below the axes, and a shared legend is placed outside the plotting area.

### Evidence and reproducibility

All 12 original 3k checkpoints and initialization records were recovered from the published Release and checked against the canonical image/reference metadata. We rendered **316 test images** on an RTX 4090 without retraining. The maximum absolute difference from the historical means was approximately `1.91e-7 dB` for PSNR, `2.09e-8` for SSIM and `3.55e-6` for LPIPS. The main table retains the original quality and training-time measurements; independently verified alignment supplies the absolute ATE records.

Counter and Garden add **eight fresh 3k checkpoints and 216 test renders**, giving **532 native test renders** in total. Counter uses 210 training / 30 test images; Garden uses 161 / 24. The new run uses Python 3.11, PyTorch 2.6.0 with CUDA 12.4 and the same frozen model weights and numerical settings. All test means come from the full held-out sets.

On 24 GiB GPUs, DA3 moves transformer weights between CPU and GPU and clears unused autocast caches to fit the full input sequence. Image count, resolution, precision, global attention and parameters stay unchanged. A three-training-image regression check produced identical depth, confidence, camera poses and intrinsics; full 210-image inference also passed. This runtime policy is recorded in the CSV, and its transfers are included in initialization time.

[Per-image scores](Part1/Result/per_image_metrics.csv) and [checkpoint verification](Part1/Result/checkpoint_verification.csv) retain the measured evidence. Private JSON/logs are archived outside the repository; figures and tables read the CSVs directly. Native checkpoint files and full rendering assets remain local. The historical A6000 timing must not be compared directly with RTX 4090 costs.

<details>
<summary>Part 1 code and commands</summary>

[`run_experiment.py`](Part1/run_experiment.py) is the public entry; [Tools](Part1/Tools/README.md) contains initialization, training, scoring and recording code. [Evaluation](Part1/Evaluation) generates the workflow, rendering comparison, table and separate convergence figure. Run from the project root in the configured environment:

```bash
bash Scripts/run.sh part1 --report                # Rebuild figures/tables from Result CSVs
bash Scripts/run.sh part1 --stage prepare          # Prepare derived camera/image adapters
bash Scripts/run.sh part1 --dry-run                # Inspect the 20-case training plan
bash Scripts/run.sh part1 --stage restore-release  # Restore the released 3k models
bash Scripts/run.sh part1 --stage evaluate-release --wait-for-gpu
bash Scripts/run.sh part1 --run bonus_3k_new --datasets bonus --training-iterations 3000 --gpus 1 2 5 7
```

Fresh training uses the pinned Part 1 environment and model assets. The default 15k trajectory saves 3k/15k states; `--training-iterations 3000` stops immediately after the same upstream 3k save without compressing its schedules. Existing completed stages are reused only under identical source/settings/artifact checks. `--gpus` runs independent cases in parallel; the coordinator waits for idle devices and merges records after all requested cases finish.

Environment setup and launchers are centralized in [Scripts](Scripts); see the [root environment guide](README.md#environment-setup-and-execution). Part1 uses the `part1` profile. Tools contains no shell installation/launch scripts.

</details>

Retained Part 1 scenes use `Checkpoint/Part1/<scene>/<initializer>/`, containing the 3k `point_cloud.ply` and its model, predicted-camera and training metadata. New training and restored releases publish this same layout; initialization workspaces and other iterations stay in the external run cache. Downloaded weights are read from `Pretrained/`. The current report combines the 12 verified course measurements with eight fresh Counter/Garden 3k measurements; separate historical 30k display material is archived outside the active report.

---

<a id="part2"></a>

## Part 2: integrated i3dgs under Full and Sparse inputs

### Research question and implementation

Can an integrated camera-estimation and Gaussian-reconstruction method benefit from numerical tuning, and what remains difficult when only a small training subset is available? Native **i3dgs** estimates cameras and grows/optimizes its Gaussian scene incrementally from ordered RGB images.

We compare the original numerical baseline with the validation-selected tuned configuration. The course measurements use runs 100/101. Counter/Garden use baseline run 102, tuned Full run 103, and the historical Part 3 R0 for Tuned Sparse, with the same frozen numerical presets and spatially selected Sparse inputs. Each scene is evaluated in **both Full and Sparse**. Counter/Garden use no validation set and receive no parameter tuning. The keyframe-selection and initialization algorithms are the native ones. Full/Sparse use identical parameters within a preset, seed 42 and identical held-out views under the [shared data protocol](#data).

The retained tuning changes optimization budgets and numerical settings, including stronger bootstrap optimization, more incremental Gaussian updates and a final fine-tuning phase. The exact recipes are in [the preset configuration](Part2/Tools/configs/settings.py). No keyframe replacement, backfill or non-keyframe replay method is included in this paper comparison.

![Part 2 workflow: paired Full/Sparse i3dgs reconstruction and held-out comparison](Part2/Output/part2_pipeline.png)

Each Full/Sparse input and baseline/tuned preset runs independently through native i3dgs. The single return arrow denotes incremental processing; final fine-tuning is used only by the tuned preset. Test rendering follows the shared training-only alignment protocol. Icons are schematic; the figure has no embedded title.

### Qualitative comparison

Each plate uses the same fixed test view nearest the original sequence midpoint for each dataset, read from the CSV's `preview_image_id`. Columns follow Waymo, DL3DV, Re10K, Counter and Garden; rows are reference, Full reconstruction and Sparse reconstruction. Baseline and tuned figures use the same cameras and full frames.

**Original baseline**

![Baseline i3dgs reference, Full and Sparse reconstructions](Part2/Output/part2_baseline_render_comparison.png)

**Validation-selected tuning**

![Tuned i3dgs reference, Full and Sparse reconstructions](Part2/Output/part2_tuned_render_comparison.png)

### Table 2a — Full reconstruction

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

Source: [measured main results](Part2/Result/main_results.csv), filtered to Full; deltas are calculated by Evaluation. Paper exports: [PNG](Part2/Output/table2_full.png), [LaTeX](Part2/Output/table2_full.tex).

### Table 2b — Sparse reconstruction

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
| Counter | Tuned | **19.884** | **0.5891** | **0.3904** | **0.0154** | 18.519 | 36.681 |
| Counter | Δ Tuned − Baseline | +1.667 | +0.0570 | -0.0830 | -0.0115 | +2.677 | +15.274 |
| Garden | Baseline | 19.317 | 0.4182 | 0.4534 | **0.0102** | **15.323** | **19.749** |
| Garden | Tuned | **20.154** | **0.5341** | **0.3502** | 0.0132 | 22.483 | 33.343 |
| Garden | Δ Tuned − Baseline | +0.838 | +0.1159 | -0.1031 | +0.0031 | +7.161 | +13.594 |

<!-- END TABLE PART2 SPARSE -->

Source: [measured main results](Part2/Result/main_results.csv), filtered to Sparse; deltas are calculated by Evaluation. Paper exports: [PNG](Part2/Output/table2_sparse.png), [LaTeX](Part2/Output/table2_sparse.tex).

**Finding.** Tuning improves test PSNR in all six course settings and three of four transfer settings. Counter Full drops from 23.040 to 22.217 dB, while its Sparse case improves from 18.217 to 19.884 dB. Garden improves from 24.346 to 26.165 dB in Full and 19.317 to 20.154 dB in Sparse. These test results are retained without further tuning. Full has higher tuned PSNR on Waymo, DL3DV, Counter and Garden, while Re10K still favors Sparse. More RGB inputs and larger optimization budgets therefore do not guarantee better reconstruction: the estimated geometry and views actually registered/optimized also matter.

### Recorded evidence and connection to Part 3

[Main results](Part2/Result/main_results.csv) preserve all 20 aggregates, including registration, camera errors, timing and memory. Evaluation calculates Full/Sparse differences directly from those rows. [Per-image metrics](Part2/Result/per_image_metrics.csv) contain 532 image-level scores. The 20 fixed midpoint renders are saved in `Output/Images/<dataset>/`; missing non-preview render files are not represented as available images.

Tuned Sparse uses the exact historical Part 3 R0 checkpoints, aggregate scores, per-image scores and renders on all five scenes. The retained models are in `Checkpoint/Part2/<scene>/{tuned,baseline}/{full,sparse}/`, with `hierarchy.ply`, `metadata.json` and `training.json` directly in each leaf. Original source-run identifiers remain in the CSV. Part 3 reads this shared starting point with `--r0-run tuned`; R0 is not duplicated under Part 3.

<details>
<summary>Part 2 code and commands</summary>

[`run_experiment.py`](Part2/run_experiment.py) chooses baseline/tuned, evaluation split, GPU and output switches. [Tools](Part2/Tools/README.md) separates the native model, dataset loader, runtime, metrics and records; [Evaluation](Part2/Evaluation) generates the tables and figures. Run from the project root:

```bash
bash Scripts/run.sh part2 --report                 # Rebuild retained results and figures
bash Scripts/run.sh part2 --preset baseline --datasets all --dry-run
bash Scripts/run.sh part2 --preset tuned --datasets all --dry-run
```

A new training run schedules all five scenes in Full and Sparse by default; `--datasets course` or `--datasets bonus` explicitly limits its scope while retaining the paired settings. Numerical selection uses validation; the reported test comparisons use the frozen recipes. The pinned i3dgs source and configured CUDA/PyTorch environment are required for training; source/runtime caches stay in `CV_PROJECT_CACHE`. Completed runs save scenes to `Checkpoint/Part2/<scene>/<preset>/<full|sparse>/`; native intermediate saves stay in the external experiment workspace. Downloaded weights are read from `Pretrained/`. The adjacent `training.json` lets Part 3 load the scene directly.

The `part2` environment is selected by the shared [Scripts](Scripts) entry points. Installation, existing-environment overrides and read-only checks are documented in the [root environment guide](README.md#environment-setup-and-execution).

</details>

`Result/` contains only measured aggregate and per-image CSVs. `--report` reads these CSVs directly. Execution metadata and logs live in `CV_PROJECT_CACHE/runs/Part2/<run>/`; publication images live in `Output/Images/<dataset>/` with preset, Full/Sparse and image ID in the filename. Backfill runs merge new scene rows into the existing CSVs instead of replacing the course results.

---

<a id="part3"></a>

## Part 3: controlled Sparse refinement and component ablation

### Research question and pipeline

Can repaired novel views improve the tuned Sparse i3dgs scene beyond additional optimization on its real training images? We evaluate Waymo, DL3DV, Re10K, Counter and Garden using the frozen [data and testing protocol](#data). Counter and Garden provide indoor/outdoor transfer cases with no validation tuning.

1. **R0:** load the tuned Sparse i3dgs checkpoint and its registered training views.
2. Derive target cameras from adjacent registered training views at 1/3 and 2/3 interpolation fractions. Before each round, use the current scene's depth to filter geometric overlap and uniformly retain at most 16 targets. Matched component comparisons reuse the corresponding round's targets from the producer described below.
3. Apply official **GeoQuery** restoration from both interpolation references and, where geometrically supported, a third real training reference.
4. Fuse/select supported restorations with **HAD**, blend with fixed-weight **ArtiFixer** refinement, and apply **BRPO-style MASt3R confidence masks** to determine usable generated supervision.
5. Jointly optimize the Gaussian scene using original training images and accepted generated views, with **Gaussian dropout**. This produces **R1**; regenerate supervision from R1 and repeat to obtain **R2**.

Camera poses remain fixed. Test RGB never enters generation, confidence estimation or Gaussian optimization. R0/R1/R2 are scored with the same training-only alignment and all test images.

![Part 3 workflow: Sparse R0, repaired-view supervision, Gaussian updates and R1/R2 evaluation](Part3/Output/part3_pipeline.png)

The two branches blend HAD-selected GeoQuery restorations with ArtiFixer output. The confidence module combines HAD re-scoring of the blend with BRPO-style masks. Real training views and accepted pseudo views jointly refine the Gaussians; the return arrow regenerates rendered views from the updated scene for the next round. The Render view / Real view block groups the current renders with original Sparse training images; real images remain dataset inputs, not R0 outputs. Cameras, Gaussian count and R0 evaluation alignment remain fixed. The figure is title-free, and all icons and the mask are schematic.

The final numerical recipe uses two rounds of 500 updates, generated-loss weight 0.2, learning-rate scale 1, dropout probability 0.025 and HAD threshold 0.9. GeoQuery uses timestep 199, window 3, float32 and low-resolution mode. ArtiFixer uses 25 context frames and mixing weight 0.5. R2 replaces generated supervision while retaining optimizer moments from R1. Parameters are frozen before the final comparisons.

### Comparison methods

| Method | Purpose and controlled change |
| --- | --- |
| Tuned i3dgs / R0 | The unchanged Sparse reconstruction before refinement |
| Real-only updates / R2 | Same R0, two rounds of 500 updates and two render/loss passes per update; replace generated supervision with a second real training image, matching learning rate, extra-loss weight and dropout |
| Proposed / R1 and R2 | The complete restoration, confidence and regularization pipeline |
| Official HIBS integration | Independent reconstruction from the same Sparse images/order, using official HIBS components and the tuned i3dgs numerical recipe, without a HIBS parameter search |

HIBS estimates its own cameras and uses training-neighbour PPISP appearance without held-out fitting. It is a matched local integration comparator, not an assertion about the best possible HIBS configuration or a universal SOTA ranking.

### Qualitative comparison

Columns correspond to the five scenes. Rows show reference RGB, tuned R0, real-only R2, HIBS and proposed R2. Every method uses the same fixed middle test view within each scene; images are complete frames without local zooms.

![Five-scene reference, R0, real-only, HIBS and proposed reconstruction comparison](Part3/Output/part3_render_comparison.png)

### Table 3 — Main Sparse comparison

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

Source: [main results](Part3/Result/main_results.csv). Paper exports: [table PNG](Part3/Output/table3_sparse_methods.png), [LaTeX table](Part3/Output/table3_sparse_methods.tex). The [R0/R1/R2 measurements](Part3/Result/main_results.csv) preserve per-stage quality differences.

**Finding.** Proposed R2 improves PSNR over tuned R0 on all five scenes, by approximately **0.397 / 0.317 / 0.561 / 0.552 / 0.365 dB** for Waymo / DL3DV / Re10K / Counter / Garden. It also improves each scene's SSIM and LPIPS relative to R0. The matched real-only control does not explain the complete quality gain. More refinement rounds are not uniformly better: Garden reaches higher PSNR at R1 than at R2, although R2 has lower LPIPS.

### Table 4 — Component ablation at R2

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

Source: [component measurements in the main CSV](Part3/Result/main_results.csv). Paper exports: [table PNG](Part3/Output/table4_component_ablation.png), [LaTeX table](Part3/Output/table4_component_ablation.tex).

**Interpretation.** The combined pipeline improves the starting R0, but every component is not beneficial for every scene or metric; removing HAD slightly increases Re10K PSNR. These are single-seed observations, not evidence of statistical significance. The final test ablations characterize the frozen design and do not select a new best configuration from test scores.

### Evidence and reproduction

The final study contains **40 cases**: 20 main-comparison cases plus component cases, with the shared complete-method runs counted once. It includes 25 newly executed controls/ablations and 15 audited historical cases. [Main results](Part3/Result/main_results.csv) have 100 stage-level rows; [per-image metrics](Part3/Result/per_image_metrics.csv) have 2,660 measurements; [component measurements in the main CSV](Part3/Result/main_results.csv) have 25 R2 rows. The `source_run`, `record_origin` and `experiment_run` CSV columns preserve provenance. Detailed plans, completion receipts and logs live outside the repository; report generation needs only the public CSVs and selected images.

<details>
<summary>Part 3 code and commands</summary>

[`run_experiment.py`](Part3/run_experiment.py) selects the comparison, ablation or combined suite. [Tools](Part3/Tools/README.md) contains the fixed refinement, confidence, rendering and record implementations; [Evaluation](Part3/Evaluation) produces the main/ablation tables, full-frame comparison and workflow. Run from the project root:

```bash
bash Scripts/run.sh part3 --report
bash Scripts/run.sh part3 --prepare-r0 --r0-run tuned --dry-run
bash Scripts/run.sh part3 --suite all --run next_run --r0-run tuned --dry-run
```

`comparison` reports 20 cases and runs three additional course-scene prerequisites to generate their target plans. `ablation` has 25 cases, and `all` deduplicates all required jobs into 40. Test suites cover all five scenes; validation is available only for the three course scenes. New experiments read pretrained weights from project-level `Pretrained/` and R0 from `Checkpoint/Part2/<scene>/tuned/sparse/`. `--prepare-r0` trains missing R0 scenes through the tuned Part 2 implementation; remove `--dry-run` only when starting training. If a matching Part 2 run already supplied the three course R0 scenes, the command verifies and reuses them, then trains the two bonus scenes. Retained states use `Checkpoint/Part3/<scene>/<method>/`: `ours` has `R1/` and `R2/`; the other six methods contain their final native scene files directly. Run IDs and seeds belong to execution records, not checkpoint directory layers.

Target views are computed by [the original tuned selector](Part3/Tools/data/targets.py): adjacent registered training cameras, one-third/two-thirds interpolation, at least 0.1 shared geometric support, and uniform subsampling of at most 16 eligible targets. Rotations use SLERP and translations use linear interpolation. The producer repeats selection before each round, using R0 depth for R1 and the producer's updated R1 depth for R2. Training-camera poses remain fixed; changed scene depth can change which targets pass the overlap filter.

The final course study first produced its per-round targets with the HAD/dropout pipeline without ArtiFixer, then shared them with the complete method and component comparisons. Counter and Garden used the complete pipeline as the producer. The scheduler preserves this dependency automatically: producers run first, and other arms use their matching round's generated target IDs and fractions. These execution records are saved under `CV_PROJECT_CACHE/runs/Part3/<run>/`, while Result contains only measured CSVs. Camera matrices are computed from the registered training predictions. The optional third reference is chosen at runtime by maximum visible target coverage, breaking ties by image ID. No held-out RGB or camera enters these decisions.

The retained implementation contains the final tuned recipe and paper comparison/ablation methods. The preliminary mid-point baseline and discarded exploratory variants are not runtime options. Existing tables remain the recorded historical results; restoring the implementation does not constitute a new GPU reproduction or replace those metrics. Source checkouts and runtime environments remain in `CV_PROJECT_CACHE` / `CV_PART3_CACHE`.

The shared [Scripts](Scripts) launch the `part3` environment, resolve the `part2` depth worker and the separate `artifixer` teacher environment, and keep HIBS/HAD extensions isolated. See the [root environment guide](README.md#environment-setup-and-execution) for installation order, path overrides and CPU checks. No subprocess interpreter depends on a hardcoded server username.

</details>

<!-- END GENERATED SECTIONS -->
