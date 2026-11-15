# Part 1 视频计划

围绕“初始化如何影响 3DGS 的速度、画质与训练过程”展开。主线统一使用三个课程场景、四种方法的 **3k** 结果；15k 只作延长训练补充，Mip360 单独标明使用 15k。

| 顺序 | 要讲清什么 | 建议画面 | 讲述重点与过渡 |
| --- | --- | --- | --- |
| 1 设置 | 比较不同初始化对同一 3DGS 的影响 | 正文四方法、三场景表 | COLMAP 保留标准 SfM/BA，三个冻结网络不加额外 BA；相机固定，主结果看统一 3k。说明数据划分、分辨率、点数上限与 DA3 ray-pose。 |
| 2 时间 | 得到 3k 重建需要多久 | [耗时图](results/main3k/runtime_3k.png) | 分开讲初始化、到 3k 的训练、模型保存，比较各场景初始化最快与合计最快的方法。 |
| 3 质量 | 同预算下哪些方法更好 | [指标图](results/main3k/quality_3k.png)、[同视角渲染](results/main3k/renders/) | 按场景介绍优势与失败。解释黄色框对应下一行放大图，分数仍按完整测试图计算；Mip360 用一张 [15k 补充图](results/budget15/mip360_quality_15k.png) 简短带过。 |
| 4 训练过程 | 较好结果何时出现，继续训练带来什么 | [步数曲线](results/early3k/validation_steps.png)、[时间曲线](results/early3k/validation_time.png)、[早期问题](results/early3k/held_detail.png)、[15k 补充](results/main3k/budget_extension.png) | 密集观察为独立实验：10 组完成，Re10k 两组早期平台或下降后停止。回到主批次 12 组，3k 的 PSNR 有 8 组更高，15k 的 LPIPS 有 11 组更低；训练时间增至约 6.2–8.7 倍。 |
| 5 相机误差 | 较差画质是否伴随相机不准 | [相机误差图](results/main3k/camera_errors.png) | 分开讲焦距、朝向、位置。VGGT 在三个主场景的误差都较大，Re10k 焦距问题尤其突出，引出参考 K 实验。 |
| 6 参考内参 | 内参更准能改善多少 | [3k 配对渲染](results/main3k/reference_k_3k.png) 和两行指标表 | 参考 K 在训练前用于重新反投影深度，得到匹配点云；原预测位姿保留，两个条件都新训练到 3k。PSNR 提高 1.868 dB，深度仍由 VGGT 预测。 |
| 7 讨论 | 经典几何、学习先验和 scaling 的作用 | 正文 Omega−VGGT 表，回看速度与失败图 | 经典路线利用当前图像对应与几何约束，学习路线利用预训练规律。主 3k 场景与额外 15k 场景分别说；两模型均为 1B 级，还存在训练方法和输入差异。 |

第 4 段配合 [早期同视角画面](results/early3k/held_stages.png)，讲清曲线变平可能停在较差画质，而继续训练也可能改善感知细节。结尾说明没有一种初始化在所有场景最好，3k 是时间与质量的折中，再简短交代场景与种子数量限制。

数据来源：[3k 主结果](results/main3k/public_data.json) · [独立早期观察](results/early3k/public_data.json)。
