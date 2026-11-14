# Part 1 结果与视频素材

主结果按 [Part 1 正文](../README.md) 的七节顺序解读；[视频提纲](../video-plan.md) 标明每段对应的素材。

## 当前主结果：五场景、四路线

[extended](extended/) 收录 20 组默认路线的正式 30k 测试结果，以及单独的 Re10k VGGT 参考内参诊断。

| 正文位置 | 素材 | 内容 |
| --- | --- | --- |
| 1–3：配置、耗时、最终质量 | [summary.csv](extended/summary.csv)、[public_data.json](extended/public_data.json) | 20 组数值、相机偏差、曲线节点与展示视图记录 |
| 2：耗时 | [main_time.png](extended/main_time.png) | 初始化、3DGS 训练及其合计；不包含最终测试评估 |
| 3：最终质量 | [main_quality.png](extended/main_quality.png)、[renders](extended/renders/) | PSNR / SSIM / LPIPS-VGG；固定首张测试视图及统一中心裁剪 |
| 4：课程场景收敛 | [按步数](extended/course_validation_steps.png)、[按累计时间](extended/course_validation_time.png)、[CSV](extended/course_validation.csv) | 四路线的真实验证节点，累计时间为初始化加训练、不含验证耗时；与第 2 节总耗时口径不同 |
| 4：Mip360 优化过程 | [训练 loss](extended/mip360_training_loss.png)、[CSV](extended/mip360_training.csv) | 无验证集；训练 loss 不代表留出视角质量 |
| 5：相机诊断 | [main_camera_errors.png](extended/main_camera_errors.png) | 焦距相对偏差、旋转角差、归一化相机中心 RMSE |
| 6：参考内参诊断 | [两组指标](extended/k_only_metrics.png)、[验证曲线](extended/k_only_validation.png)、[同视角渲染](extended/renders/k_only_re10k-1.png)、[CSV](extended/k_only.csv) | 原 VGGT 与参考 K + 原预测位姿；重新反投影点云后从零训练 |

预览来自已有评估输出，单视图宽度为 `min(640, 原图宽度)`；中心裁剪也在预览上完成。图像展示分辨率不改变原训练和指标计算分辨率。素材选取与来源视图记录在 `public_data.json`，数值图可用 [重绘脚本](../../scripts/p1_publication_extended.py) 从公开 JSON 生成，具体命令见 [复现说明](../../docs/part1-reproduction.md)。

## 保留的课程三路线补充素材

以下目录是最初三个课程场景 × COLMAP / VGGT / Omega 的精选结果，仍保留供引用，**不包含 DA3 或 Mip360**。需要四路线主结论时，以 `extended` 和正文为准。

- [figures](figures/)：同视角多阶段渲染、误差图与初始点云。`visual_*_stages.png` 为同一验证视角的 1k / 7k / 30k，仅覆盖上述三路线。
- [curves](curves/)：原三路线验证与高斯数量曲线。
- [cameras](cameras/)：原三路线的相机汇总与逐帧偏差。
- [metrics](metrics/)：原九组数值及其作图数据。

参考相机的来源和局限见 [数据说明](../../docs/part1-data.md)。正式测试、训练诊断和参考内参辅助实验分别解释，不混为同一种默认路线结果。
