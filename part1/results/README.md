# Part 1 结果与展示素材

当前主结果在 [main3k](main3k/)：三个课程场景、四种方法的 12 个统一 3k 检查点及配对的参考 K 3k 诊断。主模型统一来自原完整批次，3k 与 15k 的预算补充比较使用同一训练轨迹。

[early3k](early3k/) 是独立的密集观察实验，用来分析前期变化；其中 10 组完成，Re10k 的 VGGT 和 DA3 提前停止。它们的停止不影响主批次 12 组的 3k 测试齐全。[budget15](budget15/) 保留延长训练数据及 Mip360 的 15k 场景补充。

| 内容 | 素材 |
| --- | --- |
| 固定 3k 主结果与来源 | [main_summary.csv](main3k/main_summary.csv)、[public_data.json](main3k/public_data.json) |
| 初始化与到 3k 的耗时 | [runtime_3k.png](main3k/runtime_3k.png) |
| 固定 3k 测试质量 | [quality_3k.png](main3k/quality_3k.png)、[同视角与裁剪](main3k/renders/) |
| 前 3k 的密集观察 | [步数曲线](early3k/validation_steps.png)、[时间曲线](early3k/validation_time.png)、[节点及时间](early3k/summary.csv) |
| 早期平台与下降 | [局部曲线](early3k/held_detail.png)、[同视角阶段图](early3k/held_stages.png) |
| 同一批 12 组延长到 15k | [收益与成本](main3k/budget_extension.png)、[逐组对照表](main3k/comparison_3k_15k.csv) |
| 主场景相机误差 | [camera_errors.png](main3k/camera_errors.png) |
| VGGT 参考 K 的 3k 配对诊断 | [reference_k_3k.png](main3k/reference_k_3k.png)、[reference_k_summary.csv](main3k/reference_k_summary.csv) |
| Mip360 15k 场景补充 | [质量图](budget15/mip360_quality_15k.png)、[结果表](budget15/mip360_summary.csv) |

**黄色框表示局部放大的来源区域。** 带框拼图的上行是完整图，下行是框内中心区域的放大图；所有方法的裁剪位置和大小一致。PSNR、SSIM、LPIPS 在完整测试图像上计算；图上 PSNR 为单张完整图的分数，结果表为全部测试图的平均分。

返回 [Part 1 正文](../README.md) 或 [视频提纲](../video-plan.md)。
