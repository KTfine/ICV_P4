# 第三方来源与引用

本项目的 Part 1 以公开实现构建比较管线。原始方法与实现归各自作者所有；本仓库提供实验适配代码、配置及结果，不重新分发上游完整仓库或模型权重。安装时检出指定版本，保留上游仓库中的许可证与署名。完整源版本及子模块记录见 [`part1-source-lock.json`](../configs/part1-source-lock.json)。

## 代码与权重

| 组件 | 本项目用途与固定版本 | 上游许可入口 |
| --- | --- | --- |
| [COLMAP / PyCOLMAP](https://github.com/colmap/colmap) | CUDA SIFT、几何验证与 SfM；`pycolmap-cuda12==4.2.1` | [COLMAP 4.2.1 COPYING](https://github.com/colmap/colmap/blob/4.2.1/COPYING.txt)；依赖另有各自许可 |
| [VGGT](https://github.com/facebookresearch/vggt) | 相机与深度预测；commit `a288dd0f14786c93483e45524328726ab7b1b4ce` | [该源码版本 LICENSE.txt](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt) |
| [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | 相机与深度预测；commit `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6` | [该源码版本 LICENSE](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/LICENSE) |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) | 优化器、渲染器及 kNN 扩展；commit `54c035f7834b564019656c3e3fcc3646292f727d` | [该版本 LICENSE.md](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/LICENSE.md) |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity) | 测试集感知指标，`lpips==0.1.4`，VGG 主干 | [LICENSE](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE) |
| [PyTorch / torchvision](https://github.com/pytorch/vision) | Torch 2.6.0、torchvision 0.21.0；LPIPS 的预训练 VGG16 主干 | [torchvision v0.21.0 LICENSE](https://github.com/pytorch/vision/blob/v0.21.0/LICENSE)、[PyTorch v2.6.0 LICENSE](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE) |

VGGT 使用原始 [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) 权重；上游明确区分该检查点与另行发布的 Commercial 检查点，不能把源码许可或 Commercial 检查点的条款套到本次权重。见固定版本 [VGGT README](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/README.md#license)。

Omega 使用 `vggt_omega_1b_416_reproduce.pt`，即上游标记的 **VGGT-Omega-1B-416-Reproduction**。它是另一次训练获得、用于复现比较的检查点；本报告的 Omega 成绩只对应这份权重与 balanced 416 预处理。上游说明见 [固定版本 README](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/README.md) 与 [reproduction.md](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md)。获取权重需符合官方访问条件，详见 [复现步骤](part1-reproduction.md#2-获取权重)。

三份权重的实际内容由 [`part1-assets-lock.json`](../configs/part1-assets-lock.json) 的完整摘要锁定。数据采用课程提供的 Waymo、RealEstate10K 与 DL3DV 子场景；数据与模型条款各自独立，不因本仓库公开而改变。

## 方法引用

1. Johannes L. Schönberger and Jan-Michael Frahm. **Structure-from-Motion Revisited**. CVPR, 2016. [COLMAP 项目与引用说明](https://colmap.github.io/)
2. Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. **VGGT: Visual Geometry Grounded Transformer**. CVPR, 2025. [官方代码与 BibTeX](https://github.com/facebookresearch/vggt)
3. Jianyuan Wang et al. **VGGT-Ω**. 2026. [论文](https://arxiv.org/abs/2605.15195) · [官方代码](https://github.com/facebookresearch/vggt-omega)
4. Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. **3D Gaussian Splatting for Real-Time Radiance Field Rendering**. ACM Transactions on Graphics, 2023. [项目页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
5. Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. **The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**. CVPR, 2018. [项目与代码](https://github.com/richzhang/PerceptualSimilarity)

课程数据格式与参考相机读取约定参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。实际数据处理与适用限制见 [part1-data.md](part1-data.md)。
