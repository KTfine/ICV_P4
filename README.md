# ICV Project 4 · Generative Sparse-View 3D Reconstruction

本仓库按课程的三个部分组织实验。当前发布 **Part 1：稠密视图下的初始化比较**，覆盖 Re10k-1、DL3DV-2、Waymo-405841 三个课程场景及 Mip-NeRF 360 的 Counter、Stump，比较 COLMAP、VGGT、VGGT-Omega、Depth Anything 3（DA3）四条路线，**共 5 个场景、20 组正式实验**。

各路线产生相机和点云，再使用同一套 3D Gaussian Splatting（3DGS）设置训练 30,000 步。COLMAP 保留内部 BA，三个学习初始化器不加额外 BA；DA3 使用 ray pose 与深度初始化，不使用其直接高斯预测分支。比较初始化、训练及合计耗时，相机偏差，收敛过程和最终画质；另报告 Re10k 上 VGGT 的参考内参两组对照。

| 部分 | 内容 | 当前状态 |
| --- | --- | --- |
| [Part 1](part1/README.md) | COLMAP / VGGT / VGGT-Omega / DA3 初始化与 3DGS 对比 | 五场景 20 组完成，另含 VGGT 参考内参诊断 |
| Part 2 | 稀疏视图重建与 full-view / sparse-view 对照 | 待开展 |
| Part 3 | 生成辅助重建及迭代比较 | 待开展 |

## Part 1 主要结果

固定 `seed=42`，使用同场景完全相同的训练、验证和测试划分。表内为测试集 PSNR（dB，越高越好）；完整 SSIM、LPIPS、位姿和耗时见 [Part 1](part1/README.md)。

| 场景 | COLMAP + 3DGS | VGGT + 3DGS | Omega + 3DGS | DA3 + 3DGS |
| --- | ---: | ---: | ---: | ---: |
| Re10k-1 | 16.7515 | 11.3949 | **19.0540** | 14.4128 |
| DL3DV-2 | 24.4058 | 19.4298 | 22.4463 | **24.6251** |
| Waymo-405841 | 21.1280 | 18.9380 | 21.0585 | **22.2026** |
| Mip360 Counter | **28.7540** | 17.7440 | 19.0311 | 22.4784 |
| Mip360 Stump | **26.2485** | 18.9912 | 18.6610 | 18.4781 |

Omega 在 Re10k 三项指标领先；DA3 在 Waymo 三项领先，在 DL3DV 的 PSNR 领先，但该场景 COLMAP 的 SSIM / LPIPS 更好；COLMAP 在两个 Mip360 场景均领先。Omega 相对 VGGT 在 4/5 场景提高 PSNR，Stump 是例外；这不构成单变量 scaling law 验证。

Re10k 上，保留 VGGT 深度样本和预测位姿、使用参考训练内参重新反投影后，PSNR 从 11.3949 提高到 13.0987，SSIM 从 0.3191 到 0.4058，LPIPS 从 0.4996 降到 0.3635。该实验只涉及训练参考 K；完整方法与解释边界见 [Part 1 第 6 节](part1/README.md#6-vggt-参考内参实验内参准确时会怎样)。

**这些结论限于当前五个场景、指定实现与单个随机种子。** 课程参考相机未经独立真值认证；Mip360 参考来自官方 COLMAP 估计。Mip360 没有验证集，训练 loss 与最终测试分别报告。

## 阅读与复现

- [实验设置、结果图表与分析](part1/README.md)
- [七节视频讲述与素材顺序](part1/video-plan.md)
- [20 组正式结果 CSV](part1/results/extended/summary.csv)
- [环境、权重与完整运行命令](docs/part1-reproduction.md)
- [数据格式、划分与参考相机说明](docs/part1-data.md)
- [发布结果目录](part1/results/)
- [第三方来源、版本与引用](docs/third-party.md)

`scripts/` 保留实验脚本入口；`configs/` 保存最终配置、源代码版本和必要的数据划分；`part1/results/` 保存公开的精选结果。原始数据、模型权重、完整运行日志与训练点云不随 Git 仓库分发，获取与生成方式见复现文档。

## 依赖与致谢

实验基于 [COLMAP](https://github.com/colmap/colmap)、[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)、[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。数据使用课程三个子场景与官方 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 的 Counter、Stump；课程数据组织参考 [S3PO-GS](https://github.com/3DAgentWorld/S3PO-GS)。第三方代码、权重与数据遵循各自许可证；原组件版本见 [版本锁](configs/part1-source-lock.json)，DA3 见 [来源与权重配置](configs/part1-da3-source-assets.json)。

本次 Omega 指 **VGGT-Omega 416 reproduction**。模型权重和上游完整源码不在本仓库重新分发；获取方式及访问条件见复现文档。
