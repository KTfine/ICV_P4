# Part 1 结果与展示素材

当前正文使用 [budget15](budget15/) 的结果。主比较为三个课程场景 × 四方法的 12 组 15k 训练，另有 Mip360 质量补充与 VGGT 参考内参诊断。

| 内容 | 素材 |
| --- | --- |
| 主实验数字与来源 | [main_summary.csv](budget15/main_summary.csv)、[public_data.json](budget15/public_data.json) |
| 初始化与完整重建耗时 | [runtime_15k.png](budget15/runtime_15k.png) |
| 到验证最佳节点的时间 | [time_to_validation_best.png](budget15/time_to_validation_best.png) |
| 固定 15k 测试质量 | [quality_15k.png](budget15/quality_15k.png)、[同视角与裁剪](budget15/renders/) |
| 收敛和检查点选择 | [步数曲线](budget15/validation_steps.png)、[时间曲线](budget15/validation_time.png)、[节点表](budget15/validation.csv)、[验证选择与15k](budget15/selected_vs_15k.png)、[阶段图](budget15/stages/) |
| 主场景相机误差 | [camera_errors.png](budget15/camera_errors.png) |
| Mip360 简短补充 | [mip360_quality_15k.png](budget15/mip360_quality_15k.png)、[mip360_summary.csv](budget15/mip360_summary.csv) |
| 独立参考 K 诊断 | [reference_k_15k.png](budget15/reference_k_15k.png)、[reference_k_summary.csv](budget15/reference_k_summary.csv) |

`public_data.json` 记录实际指标、曲线节点和选图信息。完整渲染图与中心裁剪采用同一固定选图规则；阶段图使用同一验证视角，供观察优化过程。

返回 [Part 1 正文](../README.md) 或 [视频提纲](../video-plan.md)。
