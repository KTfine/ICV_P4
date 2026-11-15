# Part 1 结果与展示素材

结果分为两部分：[budget15](budget15/) 是三个课程场景 × 四方法的统一 15k 主比较，[early3k](early3k/) 用较密的节点观察前 3k 的变化。Mip360 质量补充与 VGGT 参考内参诊断仍使用 15k。

早期实验中 10 组完成到 3k；Re10k 的 VGGT 和 DA3 分别观察到 600、700 步后停止，直接用于分析早期平台和下降。它们没有新的固定 3k 测试结果，因此 3k 与 15k 的预算对照包含其余 10 组。

| 内容 | 素材 |
| --- | --- |
| 主实验数字与来源 | [main_summary.csv](budget15/main_summary.csv)、[public_data.json](budget15/public_data.json) |
| 初始化与完整重建耗时 | [runtime_15k.png](budget15/runtime_15k.png) |
| 到验证最佳节点的时间 | [time_to_validation_best.png](budget15/time_to_validation_best.png) |
| 固定 15k 测试质量 | [quality_15k.png](budget15/quality_15k.png)、[同视角与裁剪](budget15/renders/) |
| 前 3k 的训练变化 | [步数曲线](early3k/validation_steps.png)、[时间曲线](early3k/validation_time.png)、[节点表](early3k/validation.csv)、[汇总](early3k/summary.csv) |
| 两组早期平台或下降 | [局部曲线](early3k/held_detail.png)、[同视角阶段图](early3k/held_stages.png) |
| 固定 3k 与 15k 的画质取舍 | [三指标对照图](early3k/budget_comparison.png)、[逐组对照表](early3k/comparison.csv) |
| 继续到 15k 的变化 | [步数曲线](budget15/validation_steps.png)、[时间曲线](budget15/validation_time.png)、[节点表](budget15/validation.csv)、[验证选择与15k](budget15/selected_vs_15k.png)、[阶段图](budget15/stages/) |
| 主场景相机误差 | [camera_errors.png](budget15/camera_errors.png) |
| Mip360 简短补充 | [mip360_quality_15k.png](budget15/mip360_quality_15k.png)、[mip360_summary.csv](budget15/mip360_summary.csv) |
| 独立参考 K 诊断 | [reference_k_15k.png](budget15/reference_k_15k.png)、[reference_k_summary.csv](budget15/reference_k_summary.csv) |

两个目录各自的 `public_data.json` 保存对应图表数据。完整渲染图与中心裁剪采用同一固定选图规则；阶段图使用同一验证视角，供观察优化过程。早期实验和 15k 实验独立训练，分别画曲线。

**黄色框表示局部放大的来源区域。** 在带框的测试渲染拼图中，上行是完整图像，下行是框内中心区域的放大图；所有方法的裁剪位置和大小一致。裁剪只用于展示细节，PSNR、SSIM、LPIPS 都在完整测试图像上计算。图上的 PSNR 是该张完整图像的分数，结果表是全部测试图像的平均分。

返回 [Part 1 正文](../README.md) 或 [视频提纲](../video-plan.md)。
