# Part 1 视频计划

围绕一个问题展开：不同的相机和点云初始化，怎样影响后续 3DGS 的速度与画质？主讲三个课程场景，Mip360 只在质量部分简短补充。所有数字读取 [本轮结果](results/budget15/public_data.json)，以下按正文七节安排。

| 顺序 | 要说明的问题 | 画面与素材 | 讲述重点 |
| --- | --- | --- | --- |
| 1 设置 | 比较了什么，哪些条件相同？ | 四方法与三场景配置表 | COLMAP 含标准 BA；三种网络冻结、不加 BA；统一固定相机训练 15k，DA3 使用 ray-pose。 |
| 2 时间 | 初始化快，最终模型就更快吗？ | [耗时图](results/budget15/runtime_15k.png)、[到最佳节点的时间](results/budget15/time_to_validation_best.png) | 分开讲初始化、完整训练与最终保存；只做一次计时；较早节点耗时不是早停节省。 |
| 3 质量 | 15k 时哪个方法重建得更好？ | [指标图](results/budget15/quality_15k.png)、[同视角拼图](results/budget15/renders/) | 先看测试均值，再放大同一区域；说明各场景的优势和失败。结尾用 [Mip360 图](results/budget15/mip360_quality_15k.png) 简短补充。 |
| 4 收敛 | 15k 是否掩盖较早的好结果？ | [按步数](results/budget15/validation_steps.png)、[按时间](results/budget15/validation_time.png)、[选择前后对比](results/budget15/selected_vs_15k.png)、[阶段图](results/budget15/stages/) | 八个检查点中有 10/12 组较早达到验证最高分。先用验证集选，再报告测试；低平台不能称为好收敛。 |
| 5 相机 | 表现差是否伴随相机误差？ | [相机误差图](results/budget15/camera_errors.png) | 区分焦距、旋转、中心位置；只对当前三个场景下结论，曲线不能单独证明因果。 |
| 6 诊断 | 如果 VGGT 的内参更准呢？ | [参考 K 两组渲染](results/budget15/reference_k_15k.png) 与正文两行指标表 | 两种内参条件都训练到 15k；参考 K 与重新反投影点云一起替换，深度仍由 VGGT 预测。 |
| 7 讨论 | 几何约束、学习先验和规模各带来什么？ | 正文 Omega−VGGT 差值表，回看耗时与失败图 | 从结果讨论收益与限制；规模之外还有架构、训练方法和输入尺寸差异。 |

每组渲染固定相同视角和裁剪，讲解时指向具体边缘、纹理或结构。最后说明场景数量与单次实验的局限，并提出更多场景、种子和控制变量的后续验证方向。
