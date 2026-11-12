# Part 1 复现

以下命令面向 Linux、Conda 和 CUDA GPU，从仓库根目录执行。公开版沿用正式实验的算法、相对目录和参数，仅把机器专属路径改为环境变量，并提供权重获取/校验入口。原始图像与训练模型不在 Git 中；只有完成数据和权重准备后才能运行九组实验。

## 1. 建立独立环境

已验证的主要组合：Python 3.10.22、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、CUDA Toolkit 12.4、NumPy 1.26.4、PyCOLMAP CUDA 4.2.1。详细版本见 [依赖约束](../configs/constraints-part1-resolved.txt) 与 [源码版本锁](../configs/part1-source-lock.json)。不要用上游模型 README 中另一套 Torch 版本覆盖此环境。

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

`p1_install.sh` 检出固定版本的 VGGT、VGGT-Omega 和 3DGS，递归获取 CUDA 扩展所需的 GLM，并针对当前 Torch / CUDA 编译 `simple_knn` 与 `diff_gaussian_rasterization`。CPU/编译并行度限制为 4。不要复制其他环境的 `site-packages`，也不要通过旧项目的符号链接提供依赖。

重新打开终端时，设置相同的 `P4_ENV`、`CONDA_BASE`、`P4_CUDA_HOME`，然后再次 `source scripts/activate.sh`。嵌套 shell 使用 `bash --noprofile --norc`，避免个人启动脚本切换环境。

## 2. 获取权重

本实验需要三份权重：

| 用途 | 文件与来源 |
| --- | --- |
| VGGT | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) 的 `model.safetensors` |
| VGGT-Omega | [官方 Omega](https://github.com/facebookresearch/vggt-omega) 的 `vggt_omega_1b_416_reproduce.pt` |
| LPIPS-VGG 主干 | [torchvision VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) 的 `vgg16-397923af.pth` |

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

## 3. 准备课程数据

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

## 4. 在一张空闲 GPU 上依次运行

所有 GPU 操作，包括 COLMAP 特征提取/匹配，都经 `scripts/run_gpu.sh`。它连续三次采样、间隔两秒，要求利用率为零、显存占用不超过 64 MiB、没有计算进程，并在命令前台执行期间持有 GPU UUID 锁。如果没有满足条件的 GPU，命令停止；等待资源空闲后再启动，不能跳过 guard。

共享机器可设置共同的 `P4_GPU_LOCK_DIR`，让本管线的协作进程使用同一个锁目录。该锁不替代服务器调度器，也不能阻止其他用户另行启动作业。

下面的 Bash 函数显式固定三路线共同设置；`endpoint_pairs` 只有 DL3DV 为 10。每个阶段完成后才进入下一阶段，任一步失败即返回，不自动重试或覆盖已存在的模型。

```bash
source scripts/activate.sh

run_scene() {
  local scene="$1" data_root="$2" init_root="$3" model_root="$4"
  local config="$5" endpoint_pairs="$6"
  local method
  local -a colmap_args
  for method in colmap vggt omega; do
    colmap_args=()
    if [[ "$method" == colmap ]]; then
      colmap_args=(--colmap-device cuda --colmap-camera-model SIMPLE_PINHOLE
        --colmap-max-features 8192 --overlap 10 --quadratic-overlap
        --loop-endpoints "$endpoint_pairs" --colmap-max-runtime-seconds 1800)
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
  outputs/part1-re10k-v2 configs/part1-re10k-v2.json 0 &&
run_scene waymo-405841 data/part1-waymo-v3 initialization/part1-waymo-v2 \
  outputs/part1-waymo-v3 configs/part1-waymo-v3.json 0 &&
run_scene dl3dv-2 data/part1-dl3dv-v2 initialization/part1-dl3dv-v2 \
  outputs/part1-dl3dv-v2 configs/part1-dl3dv-v2.json 10
```

运行期间保存预测相机/点云、1k/3k/7k/15k/30k 验证记录及高斯点云、训练曲线和最终逐图测试指标。此处保持前台执行；如需后台长作业，应将整个 guard 连同日志一起托管，不能在 guard 内分离 GPU 子进程。

## 5. 汇总与公开图表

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
