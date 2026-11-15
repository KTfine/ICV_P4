# ICV Project 4 Generative Sparse View 3D Reconstruction

本仓库按课程的三个部分组织实验。当前 Part 1 比较 COLMAP、VGGT、VGGT-Omega 和 DA3 的相机与点云初始化，再用统一设置训练 3DGS。

Part 1 围绕三个问题展开：**哪种初始化更快、最终重建更好？训练多久合适？相机预测误差能解释哪些失败？**

主比较为 **Re10k-1、DL3DV-2、Waymo-405841 × 四方法，共 12 组 15k 训练**。补充前 3k 的密集观察：10 组完成到 3k，Re10k 的 VGGT 和 DA3 在早期出现平台或下降，保留为问题分析。Counter、Stump 提供额外场景的 15k 质量结果；VGGT 参考内参实验进一步检查焦距相关问题。

| 部分 | 内容 | 当前状态 |
| --- | --- | --- |
| [Part 1](part1/README.md) | 四种初始化与 3DGS 比较 | 已整理：统一耗时与质量、早期训练、相机诊断和规模扩展讨论 |
| Part 2 | 稀疏视图重建与 full-view / sparse-view 对照 | 待开展 |
| Part 3 | 生成辅助重建及迭代比较 | 待开展 |

## Part 1 主要结果

下面是固定 15k 的测试 PSNR（dB，越高越好）。完整 SSIM、LPIPS、耗时、收敛与相机诊断见 [Part 1](part1/README.md)。

| 主实验场景 | COLMAP | VGGT | Omega | DA3 |
| --- | ---: | ---: | ---: | ---: |
| Re10k-1 | 16.7391 | 11.3671 | **18.9803** | 14.4364 |
| DL3DV-2 | 23.7544 | 19.4893 | 21.6557 | **23.8695** |
| Waymo-405841 | 21.1601 | 19.0392 | 21.1079 | **22.2791** |

Omega 在 Re10k 的三项指标领先，DA3 在 Waymo 的三项指标领先；DL3DV 则由 DA3 和 COLMAP 各有优势。学习方法的初始化速度也因场景而异。

**更早的结果值得看，继续训练也有收益。** 在完成短预算实验的 10 组中，3k 的测试 PSNR 有 8 组高于 15k，但 15k 的 LPIPS 有 9 组更好。因此保留统一 15k 主比较，用密集的早期曲线补充说明训练时间与画质的取舍。需要选择检查点时，仅依据验证集。

## 阅读与复现

- [实验设置 图表与七节分析](part1/README.md)
- [视频提纲](part1/video-plan.md)
- [主实验汇总](part1/results/budget15/main_summary.csv)
- [早期训练与两种预算的对照](part1/results/early3k/summary.csv)
- [环境 运行与图表复现](docs/part1-reproduction.md)
- [数据划分与参考相机](docs/part1-data.md)
- [结果素材目录](part1/results/README.md)

`scripts/` 保存实验入口，`configs/` 保存设置、版本与划分，`part1/results/` 保存精选结果。原始数据、权重、完整模型与日志不随 Git 仓库分发。

## 依赖与致谢

实验基于 [COLMAP](https://github.com/colmap/colmap)、[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。数据使用课程三个子场景与官方 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Counter、Stump；课程数据组织参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。第三方代码、权重与数据遵循各自许可证；组件版本见 [版本锁](configs/part1-source-lock.json)，DA3 见 [来源与权重配置](configs/part1-da3-source-assets.json)。

本次 Omega 指 **VGGT-Omega 416 reproduction**。模型权重和上游完整源码不在本仓库重新分发；获取方式及访问条件见复现文档。
