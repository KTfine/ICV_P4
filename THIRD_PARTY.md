# Third-party sources and attribution

This document covers all three Parts. Upstream models, datasets, checkpoints and native renderers remain the work of their respective authors. Their original source and weight licenses continue to apply. This repository keeps experiment adapters and reporting code; downloaded sources and weights are stored separately.

Python dependency specifications are centralized in [requirements.txt](requirements.txt). [Scripts/install.sh](Scripts/install.sh) selects the matching environment and pins source checkouts; it does not download model weights. Recursive submodules use the revisions recorded by their parent checkout. The [root README](README.md#environment-setup-and-execution) explains installation and the model-directory contract.

## Part 1: initialization and conventional Gaussian Splatting

| Component | Use in the retained experiments | Source / version |
| --- | --- | --- |
| [COLMAP / PyCOLMAP](https://github.com/colmap/colmap) | Structure-from-motion initialization | `pycolmap-cuda12==4.2.1` |
| [VGGT](https://github.com/facebookresearch/vggt) | Camera, depth and point initialization | `a288dd0f14786c93483e45524328726ab7b1b4ce`; VGGT-1B weights |
| [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | Camera, depth and point initialization | `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6`; 1B-416 Reproduction weights |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Ray-pose and point initialization | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`; DA3-GIANT-1.1 weights |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) | Gaussian optimization and rendering after each initializer | `54c035f7834b564019656c3e3fcc3646292f727d`, including its simple-knn and differentiable rasterizer dependencies |

Weight filenames, releases and checksums live in [assets.py](Part1/Tools/configs/assets.py). VGGT-Omega uses balanced 416 preprocessing and the **1B-416 Reproduction** checkpoint; it is not the original self-supervised Omega checkpoint. The Part 1 DA3-GIANT-1.1 initializer is distinct from the DA3-BASE used by Parts 2 and 3.

## Part 2: integrated i3dgs reconstruction

| Component | Use in the retained experiments | Source / version |
| --- | --- | --- |
| [i3dgs](https://github.com/graphdeco-inria/i3dgs) | Integrated camera estimation and incremental Gaussian reconstruction; baseline and tuned Full/Sparse runs | `cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42` |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | i3dgs depth estimation | `40674546e40144452ec93035ac77d762f4b5d16f`; DA3-BASE weights |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Monocular depth component within i3dgs | Pinned i3dgs submodule; Small / ViT-S weights |
| [XFeat / LighterGlue](https://github.com/verlab/accelerated_features) | Local features and image matching within i3dgs | Pinned i3dgs `submodules/xfeat`; `xfeat.pt` and `xfeat-lighterglue.pt` |
| [MegaLoc](https://github.com/gmberton/MegaLoc) | Global image descriptors for initialization and matching | `5fe0dd697c4a70ba3e23607f6716ab3c606b16db`; `gberton/MegaLoc` weights |
| i3dgs simple-knn / differentiable rasterizer | Gaussian geometry operations and rendering | Sources retained inside the pinned i3dgs checkout, including its GLM submodule |
| [fused-ssim](https://github.com/rahul-goel/fused-ssim) | Fused structural-similarity loss | `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38` |
| [GraphDeco Viewer](https://github.com/graphdeco-inria/graphdecoviewer) | Upstream runtime dependency; paper runs disable the interactive viewer | `e38ebe5b1aa663a0cb3e1f06a2383f9128ef56b4` |

The adapters in [runtime.py](Part2/Tools/execution/runtime.py) validate source/weight identities and handle official-model compatibility. Baseline and tuned settings reuse the same upstream model implementation.

## Part 3: Sparse refinement and comparison components

Part 3 reuses the tuned i3dgs backbone and associated components listed under Part 2. DA3-BASE also supplies depth conditioned on reconstructed training cameras. The following components are added for refinement or the retained comparison arms.

| Component | Use in the retained experiments | Source / version |
| --- | --- | --- |
| [GeoQuery](https://github.com/xiaoc7/GeoQuery) | Frozen bidirectional generated-view restoration | `8439c4ffdf87783c9dbc29329c72df77ab13e01d`; `geoquery_window_size3_down1.pkl` |
| [Stable Diffusion Turbo](https://huggingface.co/stabilityai/sd-turbo) | GeoQuery's pretrained diffusion base | Local `Pretrained/sd-turbo/`, loaded through Diffusers |
| [MASt3R](https://github.com/naver/mast3r) / [DUSt3R](https://github.com/naver/dust3r) | Image correspondences for epipolar confidence masks | MASt3R `f5209afc300cec36239a7ac992263f36847bbba0` and its pinned DUSt3R submodule |
| [BRPO](https://arxiv.org/abs/2602.21535) | Alternating refinement and confidence-mask formulation | BRPO-style integration; not a complete reproduction of its original pipeline |
| [HAD](https://github.com/xiliu8006/HAD) | Hallucination scoring and supported-restoration selection | `484afb4ef24fb62de56c2233123e8030cb82c604`; `ckpt_0000000000010000.pt` |
| [ArtiFixer](https://github.com/nv-tlabs/ArtiFixer) | Frozen multi-view/video restoration, conservatively fused with GeoQuery results | `58063e77ea9d19b5b2b0faf4ec41d8b8d7cdb5f0`; `artifixer-1.3b.pt` |
| [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | ArtiFixer's base model configuration and VAE | Local `Pretrained/Wan2.1-T2V-1.3B-Diffusers/` |
| [3DGRUT-ArtiFixer](https://github.com/nv-tlabs/3DGRUT-ArtiFixer) | Camera-conditioning helper used by ArtiFixer | `6e913637ac3c1430f42619377db5dd0bb996e0a7`; only `camera_models.py` is exposed to the teacher worker |
| [DepthPro](https://github.com/apple/ml-depth-pro) | Training-image-only metric scale for teacher camera conditioning | Local `Pretrained/DepthPro/`, loaded through Transformers; not additional Gaussian depth supervision |
| [HIBS](https://github.com/lfranke/hibs) | Official-component comparison on the same tuned i3dgs backbone | `45c4b728173b83e8610cee1901a49e66b36aa411`, including faster-beta-splatting |
| [PPISP](https://github.com/nv-tlabs/ppisp) | Appearance modeling within the HIBS comparison | `a247368047651db2e03e6f97a36e4f5bebbe5c5f` |

Dependency isolation is recorded in the `[part3]`, `[part3-had]`, `[part3-artifixer]` and `[part3-hibs]` sections of the root dependency catalog. HAD uses an isolated dependency overlay; ArtiFixer uses a separate interpreter; HIBS/PPISP use separately built native extensions. These are distinct from the downloaded weight folders.

## Shared evaluation, software and datasets

| Resource | Use / attribution |
| --- | --- |
| [LPIPS / PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | Held-out perceptual quality; `lpips==0.1.4` with the Torchvision VGG16 backbone |
| PyTorch / Torchvision; Diffusers / Transformers / Hugging Face Hub | Model execution, pretrained model interfaces and teacher pipelines; per-environment versions are in `requirements.txt` |
| NumPy / SciPy; Pillow / OpenCV; Matplotlib | Geometry, image processing, numerical evaluation and paper figures; versions are in `requirements.txt` |
| Waymo-405841, DL3DV-2 and RealEstate10K (Re10K-1) | Course-provided scene subsets and reference camera metadata, used in Parts 1–3 |
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | Counter and Garden images and official COLMAP metadata for Part 3 transfer tests |

The shared [Data protocol](Data/README.md) records splits, image preprocessing, corrected Waymo camera conventions and reference-pose-assisted Mip-NeRF training-image selection. Training-only alignment, full-intrinsics projection and the HIBS half-pixel convention conversion are local evaluation adapters. The report distinguishes those adapters and our component combination from author-released methods. Dataset images and model weights retain their original distribution terms; this attribution file does not replace the licenses shipped with those assets.
