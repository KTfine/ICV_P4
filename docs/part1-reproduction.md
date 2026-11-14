# Part 1 复现

以下命令面向 Linux、Conda 和 CUDA GPU，从仓库根目录执行。公开版沿用正式实验的算法、相对目录和参数，仅把机器专属路径改为环境变量，并提供权重获取/校验入口。原始图像与训练模型不在 Git 中；只有完成数据和权重准备后才能运行四方法 × 五场景的 20 组正式实验。另列 VGGT 在 Re10k 上的 reference-K 诊断；它不计入未知相机主对照。

## 1. 建立独立环境

已验证的主要组合：Python 3.10.22、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、CUDA Toolkit 12.4、NumPy 1.26.4、PyCOLMAP CUDA 4.2.1。原三方法环境见 [依赖约束](../configs/constraints-part1-resolved.txt)；DA3 增量由 [已解析依赖](../configs/requirements-part1-da3-additions-resolved.txt) 和 [共同依赖约束](../configs/constraints-part1-da3-resolved.txt) 固定。源码见 [源码版本锁](../configs/part1-source-lock.json)。不要用上游模型 README 中另一套 Torch 版本覆盖此环境。

本次使用 RTX A6000；整组 VGGT 推理的显存需求显著高于双图 demo，DL3DV 运行的 PyTorch reserved 峰值约 35 GB。建议使用 48 GB 显存 GPU 复现完整视图设置。该数字是 PyTorch 的 reserved 口径，不是统一测量的整卡峰值。

```bash
git clone https://github.com/KTfine/ICV_P4.git
cd ICV_P4

export P4_ENV="$HOME/conda-envs/icv-p4"
export CONDA_BASE="$(conda info --base)"
export P4_CUDA_HOME=/usr/local/cuda-12.4
conda create -y -p "$P4_ENV" python=3.10.22
source scripts/activate.sh
export CUDA_VISIBLE_DEVICES=

which python
"$CUDACXX" -V
# 直接检查指定 Toolkit：必须报告 CUDA 12.4。

python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r configs/requirements-base.txt \
  -c configs/constraints-part1.txt
bash --noprofile --norc scripts/p1_install.sh
hash -r
test "$(command -v nvcc)" = "$P4_ENV/bin/nvcc"
nvcc -V
python -m pip check
```

`activate.sh` 保持 Conda 管理的 PATH。新环境尚无 `nvcc` 时，系统的 `which nvcc` 可能仍指向另一版本，所以安装前直接检查 `$CUDACXX`。`p1_install.sh` 会在环境缺少 `bin/nvcc` 时建立包装脚本，指向指定的 CUDA 12.4 编译器；随后严格核验环境内入口与版本，再编译扩展，不修改系统 CUDA。

`p1_install.sh` 检出固定版本的 VGGT、VGGT-Omega、Depth Anything 3 和 3DGS，递归获取 CUDA 扩展所需的 GLM，并针对当前 Torch / CUDA 编译 `simple_knn` 与 `diff_gaussian_rasterization`。它还安装已锁定的 DA3 相机/深度推理依赖，从 `external/depth-anything-3/src` 导入模型；不安装其网页应用、streaming 或直接 Gaussian 分支。CPU/编译并行度限制为 4。不要复制其他环境的 `site-packages`，也不要通过旧项目的符号链接提供依赖。

重新打开终端时，设置相同的 `P4_ENV`、`CONDA_BASE`、`P4_CUDA_HOME`，然后再次 `source scripts/activate.sh`。嵌套 shell 使用 `bash --noprofile --norc`，避免个人启动脚本切换环境。

## 2. 获取权重

本实验使用三种几何模型及 LPIPS 的 VGG16 权重：

| 用途 | 文件与来源 |
| --- | --- |
| VGGT | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) 的 `model.safetensors` |
| VGGT-Omega | [官方 Omega](https://github.com/facebookresearch/vggt-omega) 的 `vggt_omega_1b_416_reproduce.pt` |
| LPIPS-VGG 主干 | [torchvision VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) 的 `vgg16-397923af.pth` |
| DA3 | [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1) 的 `config.json` 与 `model.safetensors` |

目标相对路径、版本和内容摘要记录在 [`configs/part1-assets-lock.json`](../configs/part1-assets-lock.json)。获取前检查磁盘空间，并遵循对应模型许可。

**Omega 需要先在 [官方 Hugging Face 模型页](https://huggingface.co/facebook/VGGT-Omega) 申请并获准访问。** 下载脚本遵守该访问控制；需要认证时，通过当前 shell 的 `HF_TOKEN` 环境变量提供已获授权账户的令牌，不把令牌写入脚本、配置或 Git。此处没有将本地已持有权重视为其他账户的下载授权。

Omega 使用 **416 reproduction** 检查点。其下载入口当前为 `revision=main`，但文件必须通过固定的完整 SHA-256 `e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896` 校验。目标目录中的 `1041e80...` 只是本地沿用的目录标签，不能作为已经核实的官方 revision。若上游 `main` 将来指向另一内容，脚本会因摘要不符停止，不会静默替换实验权重。

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES= python scripts/p1_setup_assets.py --download
```

也可自行按锁文件的路径下载，然后只执行校验：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_setup_assets.py
```

成功后脚本生成当前工作目录专用的 `configs/reusable-assets.json`，并准备 `cache/torch/hub/checkpoints/` 中的 VGG16 缓存。模型推理与 LPIPS 评估使用本项目内的校验副本；不依赖外部旧项目或临时在线下载。权重登记不表示已完成任何正式实验。

## 3. 准备五个场景

按 [数据说明](part1-data.md) 将课程三个子场景放到 `data/course/`，保持原目录、文件名和元数据。以下步骤仅使用 CPU：

```bash
source scripts/activate.sh
export CUDA_VISIBLE_DEVICES=

python scripts/p1_prepare.py --scene re10k-1 \
  --source-root data/course --output-root data/part1-re10k-v2 \
  --split-policy fixed-holdout --val-mod10 8 --sparse-stride 30

python scripts/p1_prepare.py --scene dl3dv-2 \
  --source-root data/course --output-root data/part1-dl3dv-v2 \
  --split-policy fixed-holdout --val-mod10 8 --sparse-stride 30

python scripts/p1_prepare.py --scene waymo-405841 \
  --source-root data/course --output-root data/part1-waymo-v2 \
  --split-policy fixed-holdout --val-mod10 8 --sparse-stride 10

python scripts/p1_waymo_reference_fix.py \
  --source-manifest data/part1-waymo-v2/waymo-405841/scene.json \
  --calib-source data/course/405841/FRONT/calib \
  --output-root data/part1-waymo-v3
```

预期训练 / 验证 / 测试数依次为 Re10k **185 / 28 / 28**、DL3DV **245 / 30 / 31**、Waymo **159 / 20 / 20**。Re10k 另外排除 38 张与留出内容重复的训练帧。生成的 `scene.json` 保留原始帧序号、划分、像素内容摘要和参考相机；请在初始化前核对计数。

Waymo 的 `v2` 与 `v3` 目录是固定管线的两个阶段：`v2` 保存共同图像准备结果，`v3` 保存固定外参修正后的参考。初始化输出仍使用 `initialization/part1-waymo-v2` 路径；初始化器不读取参考相机数值，故该命名不表示使用另一套主实验设置。

Mip-NeRF 360 使用官方 Counter 的 `images_2` 与 Stump 的 `images_4`。下载器只获取这些图像和 `cameras.bin/images.bin` 参考，不使用官方 `points3D`。也可从官方压缩包手动独立复制相同文件到下列目录，然后执行 prepare。两种方式均需遵循数据源条款。

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_assets.py --root "$P4_ROOT" --workers 4
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_prepare.py \
  --source data/extra/mipnerf360/counter --image-dir images_2 \
  --scene mip360-counter --output data/part1-mip360-v1/mip360-counter
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_prepare.py \
  --source data/extra/mipnerf360/stump --image-dir images_4 \
  --scene mip360-stump --output data/part1-mip360-v1/mip360-stump
```

Counter 预期 **210 / 0 / 30**，Stump 预期 **109 / 0 / 16**。两者按字典序文件名每 8 张留 1 张测试，没有验证集；固定训练 30k，不在测试集上选择检查点。[公开划分文件](../configs/splits/) 可用于核对实际准备结果。图像在准备与 3DGS 中不再缩小；模型各自的网络输入缩放不改变 3DGS 的输出分辨率。

## 4. 在一张空闲 GPU 上依次运行

所有 GPU 操作，包括 COLMAP 特征提取/匹配，都经 `scripts/run_gpu.sh`。它连续三次采样、间隔两秒，要求利用率为零、显存占用不超过 64 MiB、没有计算进程，并在命令前台执行期间持有 GPU UUID 锁。如果没有满足条件的 GPU，命令停止；等待资源空闲后再启动，不能跳过 guard。

共享机器可设置共同的 `P4_GPU_LOCK_DIR`，让本管线的协作进程使用同一个锁目录。该锁不替代服务器调度器，也不能阻止其他用户另行启动作业。

下面先运行 COLMAP、VGGT 与 Omega，再补 DA3，共 20 组。课程视频用 sequential matching，`endpoint_pairs` 只有 DL3DV 为 10；Counter/Stump 用 exhaustive matching。VGGT 518 crop 和 Omega 416 balanced 保持原始前馈设置，三种学习模型均不加 BA。每个阶段完成后才进入下一阶段，任一步失败即返回，不自动重试或覆盖已存在的模型。

```bash
source scripts/activate.sh

run_scene() {
  local scene="$1" data_root="$2" init_root="$3" model_root="$4"
  local config="$5" endpoint_pairs="$6" matching="$7"
  local method
  local -a colmap_args
  for method in colmap vggt omega; do
    colmap_args=()
    if [[ "$method" == colmap ]]; then
      colmap_args=(--colmap-device cuda --colmap-camera-model SIMPLE_PINHOLE
        --colmap-max-features 8192 --colmap-max-runtime-seconds 1800
        --colmap-matching "$matching")
      if [[ "$matching" == sequential ]]; then
        colmap_args+=(--overlap 10 --quadratic-overlap --loop-endpoints "$endpoint_pairs")
      fi
    fi
    bash --noprofile --norc scripts/run_gpu.sh -- \
      python scripts/p1_initialize.py \
      --scene "$data_root/$scene/scene.json" --method "$method" \
      --output "$init_root/$scene/$method" --seed 42 \
      --max-points 100000 --confidence-drop 0.2 "${colmap_args[@]}" || return

    bash --noprofile --norc scripts/run_gpu.sh -- \
      python scripts/p1_train.py \
      --manifest "$data_root/$scene/scene.json" \
      --initialization "$init_root/$scene/$method" \
      --output "$model_root/$scene/$method" \
      --iterations 30000 --seed 42 --expected-protocol "$config" || return

    bash --noprofile --norc scripts/run_gpu.sh -- \
      python scripts/p1_evaluate.py \
      --manifest "$data_root/$scene/scene.json" \
      --initialization "$init_root/$scene/$method" \
      --model "$model_root/$scene/$method" \
      --split test --iteration 30000 || return
  done
}

run_scene re10k-1 data/part1-re10k-v2 initialization/part1-re10k-v2 \
  outputs/part1-re10k-v2 configs/part1-re10k-v2.json 0 sequential &&
run_scene waymo-405841 data/part1-waymo-v3 initialization/part1-waymo-v2 \
  outputs/part1-waymo-v3 configs/part1-waymo-v3.json 0 sequential &&
run_scene dl3dv-2 data/part1-dl3dv-v2 initialization/part1-dl3dv-v2 \
  outputs/part1-dl3dv-v2 configs/part1-dl3dv-v2.json 10 sequential &&
run_scene mip360-counter data/part1-mip360-v1 initialization/part1-mip360-v1 \
  outputs/part1-mip360-v1 configs/part1-mip360-v1.json 0 exhaustive &&
run_scene mip360-stump data/part1-mip360-v1 initialization/part1-mip360-v1 \
  outputs/part1-mip360-v1 configs/part1-mip360-v1.json 0 exhaustive
```

DA3 必须显式传 `--pose-decoder ray`；公开成绩不对应脚本兼容保留的 `camera` 默认选项。课程视频使用 `middle`，Counter/Stump 使用预先固定的 `saddle_balanced`。共同设置为 `process_res=504`、`upper_bound_resize`、全训练帧一次输入、相机+深度反投影、100k 点预算及每帧置信度底部 20% 排除；`infer_gs=False`，随后仍训练同一个 3DGS。

```bash
run_da3() {
  local scene="$1" data_root="$2" init_root="$3" model_root="$4"
  local config="$5" strategy="$6"
  bash --noprofile --norc scripts/run_gpu.sh -- \
    python scripts/p1_da3_initialize.py \
    --scene "$data_root/$scene/scene.json" --output "$init_root/$scene/da3" \
    --checkpoint checkpoints/hf/depth-anything--DA3-GIANT-1.1/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19 \
    --checkpoint-lock configs/part1-da3-source-assets.json \
    --pose-decoder ray --ref-view-strategy "$strategy" || return
  bash --noprofile --norc scripts/run_gpu.sh -- \
    python scripts/p1_train.py --manifest "$data_root/$scene/scene.json" \
    --initialization "$init_root/$scene/da3" --output "$model_root/$scene/da3" \
    --iterations 30000 --seed 42 --expected-protocol "$config" || return
  bash --noprofile --norc scripts/run_gpu.sh -- \
    python scripts/p1_evaluate.py --manifest "$data_root/$scene/scene.json" \
    --initialization "$init_root/$scene/da3" --model "$model_root/$scene/da3" \
    --split test --iteration 30000 || return
}
run_da3 re10k-1 data/part1-re10k-v2 initialization/part1-da3-ray-v1 \
  outputs/part1-da3-ray-v1 configs/part1-da3-ray-protocol.json middle &&
run_da3 waymo-405841 data/part1-waymo-v3 initialization/part1-da3-ray-v1 \
  outputs/part1-da3-ray-v1 configs/part1-da3-ray-protocol.json middle &&
run_da3 dl3dv-2 data/part1-dl3dv-v2 initialization/part1-da3-ray-v1 \
  outputs/part1-da3-ray-v1 configs/part1-da3-ray-protocol.json middle &&
run_da3 mip360-counter data/part1-mip360-v1 initialization/part1-mip360-ray-v1 \
  outputs/part1-mip360-ray-v1 configs/part1-mip360-v1.json saddle_balanced &&
run_da3 mip360-stump data/part1-mip360-v1 initialization/part1-mip360-ray-v1 \
  outputs/part1-mip360-ray-v1 configs/part1-mip360-v1.json saddle_balanced
```

运行期间保存预测相机/点云、1k/3k/7k/15k/30k 检查点、高斯点云、训练曲线和最终逐图测试指标。课程三场景记录验证指标；Counter/Stump 的验证集为空，对应指标为空值，不代入测试分数。此处保持前台执行；如需后台长作业，应将整个 guard 连同日志一起托管，不能在 guard 内分离 GPU 子进程。

## 5. VGGT reference-K 诊断

完成原 Re10k VGGT 的 30k 基线后，使用 [`part1-camera-depth-oracle-v1.json`](../configs/part1-camera-depth-oracle-v1.json)。脚本按原每帧点块恢复原 100k 样本的源像素和 camera-z 深度，再用参考训练 K 与原预测位姿反投影。从 3DGS 第 0 步起，相机与点云就是一致的；RGB、采样身份和数量保持一致，XYZ 随 K 改变。深度仍是原 VGGT 的预测，没有重新条件化网络。

公开脚本仅保留两个条件：`pred-k-pred-pose` 用于数值一致性校验并复用原始基线，`ref-k-pred-pose` 进行新的 30k 训练。每个条件采用正常的相机/点云联合尺度规范化与 train-only Sim(3) 评估；不固定原来的评价映射或训练 extent。这是参考内参辅助的完整管线诊断，不加入未知相机主表，也不保证上界。

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_camera_depth_oracle.py prepare \
  --config configs/part1-camera-depth-oracle-v1.json
CUDA_VISIBLE_DEVICES= python scripts/p1_camera_depth_oracle.py audit \
  --config configs/part1-camera-depth-oracle-v1.json
bash --noprofile --norc scripts/run_gpu.sh -- \
  python scripts/p1_train.py \
  --manifest data/part1-re10k-v2/re10k-1/scene.json \
  --initialization initialization/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose \
  --output outputs/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose \
  --iterations 30000 --seed 42 --expected-protocol configs/part1-camera-depth-oracle-v1.json
bash --noprofile --norc scripts/run_gpu.sh -- \
  python scripts/p1_evaluate.py \
  --manifest data/part1-re10k-v2/re10k-1/scene.json \
  --initialization initialization/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose \
  --model outputs/part1-camera-depth-oracle-v1/re10k-1/ref-k-pred-pose \
  --split test --iteration 30000
```

源深度由 float32 PLY 恢复，继承其导出舍入；脚本检查源像素网格、原控制回投一致性与重新投影误差。无需新的模型推理。不能只换训练相机而沿用与之不一致的固定点云来复现这一诊断。

## 6. 汇总与公开图表

20 组主实验与单独 K 诊断的公开图表可以直接从已发布轻量数据重画，无需模型、原始数据、网络或 GPU：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_publication_extended.py \
  --output-root outputs/part1-extended-figure-reproduction
```

该入口读取 `part1/results/extended/public_data.json`，重画 8 张图并输出 5 张 CSV；已保存的渲染拼图继续使用公开 PNG，不重新渲染或训练。图表重画不构成一次独立实验或新的测速。

`--source-root /path/to/full/project` 是维护者从完整内部归档刷新公开素材的入口。它依赖未随仓库分发的 `outputs/part1-da3-comparison/summary.json`、`outputs/part1-mip360-comparison/summary.json`，以及其中登记的全部正式运行产物和已有评估 PNG；上述运行命令不会自动生成这两份汇总。普通读者重画本次公开图表时使用默认数据或显式 `--data part1/results/extended/public_data.json`；独立重跑得到的新成绩应从各运行的指标文件读取。

以下保留的 `p1_report.py` 命令汇总最初三方法 × 三课程场景，不包括新增 DA3/Mip360。全部正式运行的原始指标都在各输出目录的 `evaluation/test_30000/metrics.json`；训练是否完成以 `training_status.json` 为准。

从完成的运行产物生成报告（CPU）：

```bash
source scripts/activate.sh
export CUDA_VISIBLE_DEVICES=

python scripts/p1_report.py --root "$P4_ROOT" --scenes re10k-1 \
  --data-root data/part1-re10k-v2 --initialization-root initialization/part1-re10k-v2 \
  --model-root outputs/part1-re10k-v2 --report-root outputs/part1-re10k-v2/report

python scripts/p1_report.py --root "$P4_ROOT" --scenes waymo-405841 \
  --data-root data/part1-waymo-v3 --initialization-root initialization/part1-waymo-v2 \
  --model-root outputs/part1-waymo-v3 --report-root outputs/part1-waymo-v3/report

python scripts/p1_report.py --root "$P4_ROOT" --scenes dl3dv-2 \
  --data-root data/part1-dl3dv-v2 --initialization-root initialization/part1-dl3dv-v2 \
  --model-root outputs/part1-dl3dv-v2 --report-root outputs/part1-dl3dv-v2/report

python scripts/p1_publication_figures.py --root "$P4_ROOT" --out part1/results
```

只想复算已发布的指标、曲线与相机图，无需数据、GPU或权重，可以使用公开的轻量作图数据：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_publication_figures.py \
  --from-data part1/results/metrics/publication_data.json \
  --out outputs/part1-figure-reproduction
```

这条命令复画已有实验数据，不是重新训练或独立复现实验成绩。表中的运行时间来自实际实验，换一台机器重画不会产生新的测速结果。

需要从已完成的模型重建精选渲染、初始点云和阶段图时，执行：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_export_publication.py --mode cpu
bash --noprofile --norc scripts/run_gpu.sh -- \
  python scripts/p1_export_publication.py --mode render
CUDA_VISIBLE_DEVICES= python scripts/p1_publication_visuals.py --root . \
  --assets outputs/part1-publication-assets --out part1/results/figures
```

第二步只读取已保存的 1k / 7k / 30k 模型，渲染固定验证视角，不重新训练。生成阶段图需要保留对应的点云与 SH 阶数元数据。

CPU 检查可运行：

```bash
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p 'test_*.py'
```

数值可能随 GPU、底层库和并行运算产生小幅差异；固定 seed 不保证逐比特相同。不要根据测试集结果修改参数、重新分组或挑选检查点。若输入计数、内容、环境或参考约定不一致，应先定位差异，再报告新的实验条件。

第三方源码、权重许可与论文引用见 [third-party.md](third-party.md)。
