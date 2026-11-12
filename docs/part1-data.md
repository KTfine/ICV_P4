# Part 1 数据与评估口径

使用课程发布的 **Waymo-405841、Re10k-1、DL3DV-2** 子场景。请通过课程提供的下载入口获取原始压缩包，并遵循原数据集许可。本仓库不重新分发原始数据；从完整 Waymo、RealEstate10K 或 DL3DV 自行抽取另一段视频，不能视为复现这里的三个场景。

## 输入目录

在仓库根目录下独立存放数据，保留原文件名，不混入备份图像：

```text
data/course/
├── 405841/FRONT/
│   ├── rgb/          # 199 张 1920×1280 PNG
│   ├── calib/        # 每张图对应的标定 TXT
│   ├── gt/           # 课程参考位姿
│   └── gt_old/       # 准备阶段核验坐标平移一致性
├── Re10k-1/
│   ├── images/       # 279 张 256×256 PNG
│   ├── cameras.json
│   └── intrinsics.json
└── DL3DV-2/
    ├── rgb/          # 306 张 256×256 PNG
    ├── cameras.json
    └── intrinsics.json
```

脚本对图像、标定和位姿建立一一对应关系；核验文件字节与解码 RGB 内容，记录准备后的数据清单。Re10k / DL3DV 采用字节不变的复制。Waymo 使用统一标定去畸变，调整输出焦距使 1920 × 1280 网格都有有效双线性采样支持；它保留输出像素数，视场会随去畸变改变。

## 均匀留出与重复图像

对按原始时间排列的文件赋予零基 `frame_id=i`，不因删除/排除图像重新编号：

```text
i % 10 == 8  → validation
i % 10 == 5  → test
其余          → nominal training
```

若候选训练图像与任意验证/测试图像的解码 RGB 完全相同，只把该训练记录标记为 `excluded`。留出锚点保持固定；不合并、扩大或移动验证/测试集。验证与测试互相重复会报错。处理后的结果为：

| 场景 | train | val | test | excluded | 训练内独立 RGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Re10k-1 | 185 | 28 | 28 | 38 | 121 |
| Waymo-405841 | 159 | 20 | 20 | 0 | 159 |
| DL3DV-2 | 245 | 30 | 31 | 0 | 245 |

三个场景均无跨集合的完全重复 RGB。这项检查不等于所有邻近视图在视觉上互不相似；视频中相邻帧本来就相近。Part 1 使用完整训练集合，`sparse_stride` 只是保护后续 Part 2 可能使用的原始帧位置，不表示当前按 1/10 或 1/30 训练。

## 参考相机与 Waymo 坐标修正

Re10k / DL3DV 保留课程参考：四元数按 `xyzw` 解读，位姿使用 OpenCV camera-to-world，归一化内参乘以原图宽高。其长度单位未经独立验证，位置误差不标为米。

Waymo 使用固定标定组合：

```text
Q = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
T_corrected = T_course @ Q4 @ inverse(Tr_velo_to_cam4) @ inverse(Q4)
```

`Q4` 是 `Q` 的齐次形式。车辆原点与相机安装位置不同，转弯时二者的轨迹也不同，因此组合完整旋转和平移。这里的前提是：课程 pose 表示 OpenCV 对齐坐标轴下的车体原点位姿。课程导出代码未提供；训练图像几何支持这一解释，但不能据此把修正参考称为完全认证的传感器真值。

该变换只由元数据确定，没有从任何方法的预测中拟合偏移。图像、内参、帧序号和划分均保持不变，仍有部分转弯配对的残余误差。参考校正代码为 [`scripts/p1_waymo_reference_fix.py`](../scripts/p1_waymo_reference_fix.py)。三条路线统一使用修正后的参考，相机和点云初始化仍只接收训练 RGB。

## 测试与位姿指标

训练使用各初始化器预测的相机、内参和点云。评估只用训练相机拟合一次全局 Sim(3)（统一旋转、平移和尺度），把参考验证/测试相机变换到模型坐标系。一般轨迹用相机中心 Umeyama 对齐；近共线轨迹按预定退化规则，用训练相机的平均相对朝向确定全局旋转。没有单独优化测试位姿。

测试固定使用 30,000 步模型；PSNR、SSIM、LPIPS-VGG 均逐图计算再平均。nATE 等于相机中心 RMSE 除以参考训练轨迹的 RMS 半径；百分比形式方便表达尺度无关的相对偏差。相机误差描述与课程参考的一致性，参考自身仍可能有误差。

课程数据格式与坐标定义的外部参考：[S3PO-GS loader](https://github.com/3DAgentWorld/S3PO-GS/blob/main/utils/dataset.py)、[Waymo 405841 配置](https://github.com/3DAgentWorld/S3PO-GS/blob/main/configs/mono/waymo/405841.yaml)、[Waymo 数据定义](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto)。这些来源说明原始约定，不替代对课程副本的实际检查。
