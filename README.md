# ICV Project 4 Generative Sparse View 3D Reconstruction

本仓库按课程三个部分组织实验。Part 1 比较 COLMAP、VGGT、VGGT-Omega 和 DA3 的相机与点云初始化，再用统一 3DGS 设置重建。

**主比较是三个课程场景 × 四种方法，共 12 组固定 3k 结果。** 重点回答哪种初始化更快、画质更好，以及初始相机怎样影响训练。密集的前 3k 观察解释早期变化，15k 只作延长训练补充；另有 Mip360 15k 场景补充和 VGGT 参考内参的 3k 配对诊断。

| 部分 | 内容 | 当前状态 |
| --- | --- | --- |
| [Part 1](part1/README.md) | 四种初始化与 3DGS 比较 | 已完成 3k 主比较、耗时、收敛与相机诊断 |
| [Part 2](Part2/README.md) | i3dgs Full/Sparse reconstruction and controlled ablations | Code and frozen splits available; results and video remain local |
| Part 3 | 生成辅助重建及迭代比较 | 待开展 |

## Part 1 主要结果

固定 3k 的测试 PSNR（dB，越高越好）：

| 主实验场景 | COLMAP | VGGT | Omega | DA3 |
| --- | ---: | ---: | ---: | ---: |
| Re10k-1 | 16.7396 | 11.3538 | **18.7534** | 14.4293 |
| DL3DV-2 | **24.1430** | 19.5751 | 22.4402 | 23.7905 |
| Waymo-405841 | 21.4567 | 19.2227 | 21.1628 | **22.6532** |

Re10k-1 的三项测试指标均由 Omega 领先。DL3DV-2 中，COLMAP 的 PSNR 和 SSIM 最高，Omega 的 LPIPS 最低。Waymo-405841 的三项测试指标均由 DA3 领先。

主实验采用统一的较短预算比较效率。延长到 15k 仍能改善部分感知质量，同时显著增加训练时间；具体取舍见 [Part 1 第 4 节](part1/README.md#4-训练过程较早的好结果与继续训练的收益)。

## 阅读与复现

- [实验设置、图表与七节分析](part1/README.md)
- [视频提纲](part1/video-plan.md)
- [3k 主结果](part1/results/main3k/main_summary.csv)
- [同一批次 3k 与 15k 对照](part1/results/main3k/comparison_3k_15k.csv)
- [环境、运行与图表复现](docs/part1-reproduction.md)
- [数据划分与参考相机](docs/part1-data.md)
- [结果素材目录](part1/results/README.md)

`scripts/` 保存实验入口，`configs/` 保存设置与版本，`part1/results/` 保存精选结果。原始数据、权重、完整模型与日志不随 Git 分发。

## 依赖与致谢

实验基于 [COLMAP](https://github.com/colmap/colmap)、[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。数据使用课程三个子场景与官方 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Counter、Stump；课程数据组织参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。第三方代码、权重与数据遵循各自许可证；组件版本见 [版本锁](configs/part1-source-lock.json)，DA3 见 [来源与权重配置](configs/part1-da3-source-assets.json)。

本次 Omega 指 **VGGT-Omega 416 reproduction**。模型权重和上游完整源码不在本仓库重新分发；获取方式及访问条件见复现文档。
