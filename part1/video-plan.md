# Part 1 视频计划

围绕一个问题展开：**同样训练 3DGS，初始相机和点云不同，会怎样影响速度、画质和训练过程？**

主线使用三个课程场景、四种方法的统一 15k 结果；前 3k 的密集观察用于解释训练变化，Mip360 只在质量部分简短补充。数字来源：[15k 主结果](results/budget15/public_data.json) · [早期训练结果](results/early3k/public_data.json)。

| 顺序 | 这一段要讲清什么 | 建议展示的画面 | 讲述重点与过渡 |
| --- | --- | --- | --- |
| 1 设置 | 我们比较的是不同初始化对同一 3DGS 的影响。 | 正文四方法、三场景配置表 | COLMAP 使用标准 SfM 与 BA；冻结的 VGGT、Omega、DA3 不加额外 BA。之后相机固定、同样训练 15k。简述数据划分、分辨率和点数上限，DA3 使用 ray-pose。 |
| 2 时间 | 初始化更快，完整重建也更快吗？ | [耗时图](results/budget15/runtime_15k.png) | 先说清初始化、训练和最终保存三个部分。Waymo 的学习初始化更快，但三个主场景的 15k 总耗时都是 COLMAP 最短。接着问：这些时间换来了什么画质？ |
| 3 质量 | 哪些场景适合哪些方法，失败在哪里？ | [指标图](results/budget15/quality_15k.png)、[同视角渲染](results/budget15/renders/) | Re10k 中 Omega 领先；DL3DV 中 DA3 与 COLMAP 各有优势；Waymo 中 DA3 领先。放大 VGGT 的错位位置，再用 [Mip360 图](results/budget15/mip360_quality_15k.png) 补充 COLMAP 的优势。 |
| 4 训练过程 | 好结果何时出现，继续训练是否值得？ | [前3k曲线](results/early3k/validation_steps.png)、[按时间的曲线](results/early3k/validation_time.png)、[两组早期问题](results/early3k/held_detail.png)、[3k与15k比较](results/early3k/budget_comparison.png) | 前 1k 每 100 步记录，之后每 200 步。10 组完成，Re10k 的 VGGT、DA3 出现早期平台或下降后停止，用作问题分析。10 组中 3k 的 PSNR 有 8 组更高，但 15k 的 LPIPS 有 9 组更好，所以保留 15k 主比较。 |
| 5 相机误差 | VGGT 的较差表现是否伴随相机不准？ | [相机误差图](results/budget15/camera_errors.png) | 分开讲焦距、朝向和位置。VGGT 在三个主场景中的三项误差都较大，Re10k 的焦距偏差尤其明显。由此引出：如果提供准确内参会怎样？ |
| 6 参考内参 | 让 VGGT 的内参更准，能改善多少？ | [参考K两组渲染](results/budget15/reference_k_15k.png) 与正文两行指标表 | 预测位姿保留，参考 K 在训练前用于重新反投影深度，形成匹配点云。两组都看 15k：PSNR 提高 1.802 dB，另外两项也改善；深度仍由 VGGT 预测。 |
| 7 讨论 | 两条路线各带来什么，进一步扩大规模能带来什么？ | 正文 Omega−VGGT 差值表，回看速度与失败图 | 经典路线利用当前图像的匹配和几何约束，学习路线利用预训练中学到的规律。Omega 在五个场景中四个优于 VGGT，Stump 例外；两者均为 1B 级，架构、训练方法和输入也有差别。 |

讲第 4 段时，可用三个短句串起结果：“更早就能得到较高分数”“很早变平也可能停在较差画质”“更长训练对感知质量仍有收益”。配合 [同视角早期画面](results/early3k/held_stages.png) 和 [1k–15k 阶段图](results/budget15/stages/)，指向具体的结构、边缘和纹理，避免只读分数。

结尾回到实验回答的问题：没有一种初始化在所有场景都最好；训练预算要结合时间和画质指标选择；Omega 带来了多场景改进，也仍有失败场景。最后简短说明场景数量和单次运行的限制，下一步可以增加场景与种子，并控制输入尺寸等因素继续比较。
