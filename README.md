# ICV Project 4 · Generative Sparse-View 3D Reconstruction

本仓库按课程的三个部分组织实验。当前发布 **Part 1：稠密视图下的初始化比较**，覆盖 Re10k-1、Waymo-405841、DL3DV-2 三个必做场景，以及 COLMAP、VGGT、VGGT-Omega 三条路线，共九组正式实验。

三种初始化产生相机和点云，再使用同一套 3D Gaussian Splatting（3DGS）设置训练 30,000 步。比较初始化耗时、相机误差、训练收敛和最终渲染质量。

| 部分 | 内容 | 当前状态 |
| --- | --- | --- |
| [Part 1](part1/README.md) | COLMAP / VGGT / VGGT-Omega 初始化与 3DGS 对比 | 三个必做场景完成，结果与分析已整理 |
| Part 2 | 稀疏视图重建与 full-view / sparse-view 对照 | 待开展 |
| Part 3 | 生成辅助重建及迭代比较 | 待开展 |

## Part 1 主要结果

固定 `seed=42`，使用同场景完全相同的训练、验证和测试划分。表内为测试集 PSNR（dB，越高越好）；完整 SSIM、LPIPS、位姿和耗时见 [Part 1](part1/README.md)。

| 场景 | COLMAP + 3DGS | VGGT + 3DGS | Omega + 3DGS |
| --- | ---: | ---: | ---: |
| Re10k-1 | 16.7515 | 11.3949 | **19.0540** |
| Waymo-405841 | **21.1280** | 18.9380 | 21.0585 |
| DL3DV-2 | **24.4058** | 19.4298 | 22.4463 |

Omega 在本次 Re10k 场景上最好；COLMAP 在 DL3DV 上最好；Waymo 的 COLMAP 与 Omega PSNR 仅差约 0.07 dB，且 SSIM 与 LPIPS 的排序不同。VGGT 的较差结果保留在全部对比中。**这些结论适用于当前三个场景、当前实现与单个随机种子，不代表模型在完整数据集上的普遍排名。**

## 阅读与复现

- [实验设置、结果图表与分析](part1/README.md)
- [环境、权重与完整运行命令](docs/part1-reproduction.md)
- [数据格式、划分与参考相机说明](docs/part1-data.md)
- [发布结果目录](part1/results/)
- [第三方来源、版本与引用](docs/third-party.md)

`scripts/` 保留实验脚本入口；`configs/` 保存最终配置、源代码版本和必要的数据划分；`part1/results/` 保存公开的精选结果。原始数据、模型权重、完整运行日志与训练点云不随 Git 仓库分发，获取与生成方式见复现文档。

## 依赖与致谢

实验基于 [COLMAP](https://github.com/colmap/colmap)、[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。数据使用课程提供的三个子场景，其组织形式参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。第三方代码和权重遵循各自许可证；使用的精确源代码版本见 [版本锁](configs/part1-source-lock.json)。

本次 Omega 指 **VGGT-Omega 416 reproduction**。模型权重和上游完整源码不在本仓库重新分发；获取方式及访问条件见复现文档。
