# Part 1 视频讲述与素材顺序

按 [Part 1 正文](README.md) 的七节顺序讲述。先交代路线和协议，再展示结果，最后解释相机诊断与结论边界。下列素材均来自已完成实验；本提纲不要求新增训练或渲染。表中的一句话可作为各段开场。

| 段落 | 要回答的问题与讲述顺序 | 首选画面 |
| --- | --- | --- |
| 1. 路线配置 | “我们比较四种初始化方案，随后用同一套 3DGS 训练。”说明五场景、20 组、30k；明确 COLMAP 内部 BA、三个学习方法无额外 BA；DA3 用 depth + ray pose，不用直接高斯预测。补充训练 RGB、固定相机、参考留出评估边界。 | [正文配置表与数据划分](README.md#1-默认路线与统一下游配置) |
| 2. 时间成本 | “初始化快，不一定意味着最终模型获得得快。”先读初始化、训练、相加三项；本节训练墙钟包含验证，DA3 初始化计时不含前置预检和图像暂存，不能称为严格统一的端到端计时。以 DL3DV 的 COLMAP 52.49 秒对 VGGT 153.84 秒说明前馈并非必然更快，再用 Waymo、Counter 展示不同输入下的变化。 | [三类耗时图](results/extended/main_time.png) |
| 3. 最终画质 | “没有方法在全部场景和指标上领先。”依次介绍 PSNR、SSIM、LPIPS 方向，再看五场景相同测试视角和统一裁剪。Re10k、Waymo 展示学习路线优势，DL3DV 展示指标排序差异，两个 Mip360 展示 COLMAP 优势。 | [指标图](results/extended/main_quality.png)，随后依次播放下方五张四路线渲染图 |
| 4. 收敛过程 | “最终分数还需要结合训练过程观察。”先看课程验证指标随步数，再切到“初始化 + 记录训练时间”的时间轴：这里不含验证耗时，与第 2 节训练墙钟口径不同。最后看同一验证视角的阶段图，明确只有原三路线。Mip360 单独展示训练 loss，不把它称为验证质量。 | [按步数验证图](results/extended/course_validation_steps.png) → [按时间验证图](results/extended/course_validation_time.png) → [Re10k 阶段图](results/figures/visual_re10k-1_stages.png) → [Mip360 loss](results/extended/mip360_training_loss.png) |
| 5. 相机诊断 | “我们进一步检查初始化相机与参考的一致程度。”解释焦距相对差、旋转角差、相机中心 nATE；说明训练相机 Sim(3) 对齐。以 Re10k VGGT 的约 20.22% 焦距偏差引出下一节，同时说明参考不是独立真值。 | [相机误差图](results/extended/main_camera_errors.png) |
| 6. 参考内参实验 | “若给 VGGT 参考内参，并让点云从初始化开始与它一致，会怎样？”只展示原 VGGT 与参考训练 K 两组。保留原位姿、深度样本、源像素与点预算，用新 K 重反投影，再从零训练。读出 PSNR 11.3949 → 13.0987、SSIM 0.3191 → 0.4058、LPIPS 0.4996 → 0.3635。解释改善但仍存在差距。 | [两组测试指标](results/extended/k_only_metrics.png) → [两组验证曲线](results/extended/k_only_validation.png) |
| 7. 结论与局限 | “经典与学习路线各有适用条件。”总结画质与成本的场景依赖；Omega 对 VGGT 的 PSNR 在 4/5 场景提高、Stump 例外。说明架构、训练、输入同时变化，不能宣称单变量 scaling law。最后交代单场景/单种子、点数、参考来源与预训练重叠限制。 | [正式结果表](results/extended/summary.csv) 与 [正文第 7 节](README.md#7-经典路线学习路线与-scaling能得出什么) |

## 四路线最终画面的顺序

所有方法使用每个场景的第一个固定测试视角，局部为中心宽高各 25%–75% 区域。素材取自既有评估预览，单视图宽度为 `min(640, 原图宽度)`，不是原分辨率新渲染。展示时保持同一画面大小和裁剪，不按方法重新挑选“最好”的位置；参考 RGB 与四路线的列标注始终可见。

1. [Re10k-1](results/extended/renders/re10k-1.png)：结合 Omega 的三项领先，看固定视角的结构与细节。
2. [DL3DV-2](results/extended/renders/dl3dv-2.png)：比较 DA3 的 PSNR 与 COLMAP 的 SSIM / LPIPS 排序，说明单指标不能代替视觉检查。
3. [Waymo-405841](results/extended/renders/waymo-405841.png)：训练与评估使用 1920 × 1280，展示采用已保存的宽 640 预览；不能把这份裁剪称为原分辨率细节检验。
4. [Mip360 Counter](results/extended/renders/mip360-counter.png)：对应 COLMAP 在室内 360 场景的优势。
5. [Mip360 Stump](results/extended/renders/mip360-stump.png)：对应室外 360 场景，并指出 Omega 相对 VGGT 的 PSNR 并未提升。

阶段补充素材：[DL3DV 1k/7k/30k](results/figures/visual_dl3dv-2_stages.png)、[Waymo 1k/7k/30k](results/figures/visual_waymo-405841_stages.png)。这些阶段图只有 COLMAP / VGGT / Omega；DA3 的正式收敛证据是四路线验证曲线，其最终图像已在上述画面中展示。

参考 K 段可补充 [两组同视角画面](results/extended/renders/k_only_re10k-1.png)，仍使用相同第一测试视图和统一裁剪。

## 表述边界

- 第 2 节的训练墙钟包含验证；第 4 节时间轴为初始化加记录训练时间，不含验证耗时。DA3 初始化还排除了前置 preflight 与图像 staging。各图应按自身口径解释，不称严格统一的端到端计时；均不把 GPU 等待或最终测试计入其中。
- 课程验证曲线来自实际五个节点；Mip360 没有验证集，只展示训练 loss 和固定 30k 测试。不要把训练 loss 的下降说成泛化持续提升。
- 焦距是 K 的一部分；nATE 是相对参考轨迹尺度的误差，不是米。Re10k / DL3DV 为课程参考，Waymo 有位姿语义条件，Mip360 为官方 COLMAP 估计相机。
- 参考 K 实验改变相机投影和与之匹配的初始 XYZ，同时保留原预测深度样本。原组经初始化一致性核验后复用已有 30k 结果，参考 K 组新训练；不能称为“只改一个焦距数字”、独立因果分解或真值上界。
- Omega 使用 416 reproduction 检查点，不能把原版全部预训练或自监督收益直接套用。本次 4/5 场景的提升是经验观察，输入尺寸、架构与训练方案未被分别控制。
- 本视频的补充实验只讲参考 K 两组。较差的有效主对照仍完整保留。

数值以 [public_data.json](results/extended/public_data.json) 与 [summary.csv](results/extended/summary.csv) 为准；方法来源和版本见 [第三方说明](../docs/third-party.md)。
