# ICV Project 4 Generative Sparse View 3D Reconstruction

本仓库按课程的三个部分组织实验。当前 Part 1 比较 COLMAP、VGGT、VGGT-Omega 和 DA3 的相机与点云初始化，再用统一设置训练 3DGS。

主实验为 **Re10k-1、DL3DV-2、Waymo-405841 × 四方法，共 12 组 15k 训练**。每组一次初始化，并保存八个检查点，统一测量初始化、训练和最终保存时间。Mip360 Counter、Stump 提供 15k 质量补充；另有独立的 VGGT 参考内参诊断。

| 部分 | 内容 | 当前状态 |
| --- | --- | --- |
| [Part 1](part1/README.md) | 四种初始化与 3DGS 比较 | 三课程场景 12 组 15k 实验完成，另含 Mip360 与参考内参补充 |
| Part 2 | 稀疏视图重建与 full-view / sparse-view 对照 | 待开展 |
| Part 3 | 生成辅助重建及迭代比较 | 待开展 |

## Part 1 主要结果

下面是固定 15k 的测试 PSNR（dB，越高越好）。完整 SSIM、LPIPS、耗时、收敛与相机诊断见 [Part 1](part1/README.md)。

| 主实验场景 | COLMAP | VGGT | Omega | DA3 |
| --- | ---: | ---: | ---: | ---: |
| Re10k-1 | 16.7391 | 11.3671 | **18.9803** | 14.4364 |
| DL3DV-2 | 23.7544 | 19.4893 | 21.6557 | **23.8695** |
| Waymo-405841 | 21.1601 | 19.0392 | 21.1079 | **22.2791** |

Re10k-1 的三项测试指标均由 Omega 领先。 DL3DV-2 的 PSNR、SSIM、LPIPS 最优方法依次为 DA3、COLMAP、COLMAP。 Waymo-405841 的三项测试指标均由 DA3 领先。 较早检查点由验证 PSNR 选择，再报告对应测试结果；主表仍统一使用 15k，不按测试分数挑选节点。

## 阅读与复现

- [实验设置 图表与七节分析](part1/README.md)
- [视频提纲](part1/video-plan.md)
- [主实验汇总](part1/results/budget15/main_summary.csv)
- [环境 运行与图表复现](docs/part1-reproduction.md)
- [数据划分与参考相机](docs/part1-data.md)
- [结果素材目录](part1/results/README.md)

`scripts/` 保存实验入口，`configs/` 保存设置、版本与划分，`part1/results/` 保存精选结果。原始数据、权重、完整模型与日志不随 Git 仓库分发。

## 依赖与致谢

实验基于 [COLMAP](https://github.com/colmap/colmap)、[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。数据使用课程三个子场景与官方 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Counter、Stump；课程数据组织参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。第三方代码、权重与数据遵循各自许可证；组件版本见 [版本锁](configs/part1-source-lock.json)，DA3 见 [来源与权重配置](configs/part1-da3-source-assets.json)。

本次 Omega 指 **VGGT-Omega 416 reproduction**。模型权重和上游完整源码不在本仓库重新分发；获取方式及访问条件见复现文档。
