# Part 1 复现

当前主比较是三个课程场景、四种默认初始化、固定 15k。每组只有一次初始化，保存 1k、3k、5k、7k、9k、11k、13k、15k 八个模型。另有前 3k 的密集观察，用来分析较早的好结果、平台和下降。初始化后固定相机训练，DA3 使用 ray-pose。下面给出环境、权重、数据准备、实验运行和公开图表重画方法。

命令面向 Linux，从仓库根目录执行；需已安装 Conda、Git、C++ 编译工具、CUDA Toolkit 12.4 和兼容的 NVIDIA 驱动。

## 1. 建立独立环境

已验证的主要组合：Python 3.10.22、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、CUDA Toolkit 12.4、NumPy 1.26.4、PyCOLMAP CUDA 4.2.1。基础依赖见 [依赖约束](../configs/constraints-part1-resolved.txt)；DA3 增量由 [已解析依赖](../configs/requirements-part1-da3-additions-resolved.txt) 和 [共同依赖约束](../configs/constraints-part1-da3-resolved.txt) 固定。源码见 [源码版本锁](../configs/part1-source-lock.json)。不要用上游模型 README 中另一套 Torch 版本覆盖此环境。

实验使用 48 GB RTX A6000；复现完整视图设置建议使用相同显存容量。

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

`p1_install.sh` 检出固定版本的 VGGT、VGGT-Omega、Depth Anything 3 和 3DGS，递归获取 CUDA 扩展所需的 GLM，并针对当前 Torch / CUDA 编译 `simple_knn` 与 `diff_gaussian_rasterization`。它还安装已锁定的 DA3 相机/深度推理依赖，从 `external/depth-anything-3/src` 导入模型；不安装其网页应用、streaming 或直接 Gaussian 分支。CPU/编译并行度限制为 4。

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

**Omega 需要先在 [官方 Hugging Face 模型页](https://huggingface.co/facebook/VGGT-Omega) 申请并获准访问。** 下载脚本遵守该访问控制；需要认证时，通过当前 shell 的 `HF_TOKEN` 环境变量提供已获授权账户的令牌，不把令牌写入脚本、配置或 Git。

Omega 使用 **416 reproduction** 检查点，下载入口为 `revision=main`，文件内容以权重锁中固定的 SHA-256 为准；校验不符时停止。

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES= python scripts/p1_setup_assets.py --download
```

也可自行按锁文件的路径下载，然后只执行校验：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_setup_assets.py
```

成功后脚本生成当前工作目录专用的 `configs/reusable-assets.json`，并准备 `cache/torch/hub/checkpoints/` 中的 VGG16 缓存。模型推理与 LPIPS 评估使用本项目内的校验副本。

## 3. 准备三个主场景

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

Waymo 的 `v2` 与 `v3` 目录是固定管线的两个阶段：`v2` 保存共同图像准备结果，`v3` 保存固定外参修正后的参考。本轮初始化统一写入 `initialization/part1-runtime15-v1`；初始化器不读取参考相机数值。

以下 Mip360 数据准备为可选，运行上述 12 组主实验不需要执行。Mip360 使用官方 Counter 的 `images_2` 与 Stump 的 `images_4`。下载器只获取这些图像和 `cameras.bin/images.bin` 参考，不使用官方 `points3D`。也可从官方压缩包手动独立复制相同文件到下列目录，然后执行 prepare。两种方式均需遵循数据源条款。

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_assets.py --root "$P4_ROOT" --workers 4
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_prepare.py \
  --source data/extra/mipnerf360/counter --image-dir images_2 \
  --scene mip360-counter --output data/part1-mip360-v1/mip360-counter
CUDA_VISIBLE_DEVICES= python scripts/p1_mip360_prepare.py \
  --source data/extra/mipnerf360/stump --image-dir images_4 \
  --scene mip360-stump --output data/part1-mip360-v1/mip360-stump
```

Counter 预期 **210 / 0 / 30**，Stump 预期 **109 / 0 / 16**。两者按字典序文件名每 8 张留 1 张测试，没有验证集；使用 15k 模型评估，不在测试集上选择检查点。[公开划分文件](../configs/splits/) 可用于核对实际准备结果。图像在准备与 3DGS 中不再缩小；模型各自的网络输入缩放不改变 3DGS 的输出分辨率。

## 4 本次 15k 批次

统一配置是 [part1-budget15-v1.json](../configs/part1-budget15-v1.json)，三个场景配置分别为 [Re10k](../configs/part1-budget15-re10k.json)、[DL3DV](../configs/part1-budget15-dl3dv.json)、[Waymo](../configs/part1-budget15-waymo.json)。最大执行 15k 步，学习率调度使用 `position_lr_max_steps=30000`，增密在 15k 结束；调度长度不等于实际训练步数。

批次顺序为一次新初始化 → 15k 训练与八次保存/验证 → 固定 15k 测试 → 验证选出的节点测试。选择规则是验证 PSNR 最大、相同时取较早节点，训练过程不早停。若最佳恰为 15k，复用该次测试评估。

每个 GPU 子任务都通过 `scripts/run_gpu.sh` 的空闲检查和 UUID 锁。最多两个分片各用一张空闲卡；任务结束后的短暂等待、验证、日志、中途模型保存和最终测试评估不计入核心时间。初始化、完整优化、最终保存分别记录，CPU 与 GPU 工作均使用同步墙钟计时。报告中的 `initialization_seconds` 从原始初始化时间扣除了 VGGT 额外且单独实测的输入 RGB 核对；`initialization_raw_seconds` 和 `initialization_input_plan_excluded_seconds` 保留原值和扣除项，网络实际预处理仍计入。

DL3DV 的 DA3 初始化自动设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 以减轻显存碎片；全部 245 帧、504 输入设置、数值精度和 ray-pose 模型保持一致。

完成以上数据、权重和源码准备后，先生成当前工作区的配方核对文件。该 CPU 步骤将公开的固定设置与当前数据清单绑定，用于运行前核对。

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_prepare_recipes.py \
  --config configs/part1-budget15-v1.json \
  --template configs/part1-budget15-recipe-reference.json \
  --output-root configs/part1-budget15-reference

CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_batch.py \
  --config configs/part1-budget15-v1.json --run-id budget15-reproduction \
  --shard-count 1 --shard-index 0 --gpu auto --dry-run

# 核对计划与输入后，去掉 --dry-run 执行；GPU 操作由批次逐项调用 guard。
```

上例在一张空闲 GPU 上依次运行全部 12 组。具备两张可用空闲卡时，可由 `CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_launch.py --run-id reproduction-15k` 启动两个分片。双卡入口默认使用 GPU 0、1；其他卡号可分别通过 batch 的 `--shard-count 2`、`--shard-index 0` 或 `1` 和 `--gpu` 指定。不要同时启动单卡和双卡批次。公开批次包含三个课程场景的 12 组主实验。

输出写入 `initialization/part1-runtime15-v1` 和 `outputs/part1-runtime15-v1`，拒绝覆盖已存在的阶段目录。中断后先检查状态和日志，只有核查通过的完成项才可在显式 `--resume` 时跳过。批次检查环境、完整配方与数据划分，不允许静默变更设置。

训练结果包括 `point_cloud/iteration_N` 的八个模型、`validation/iteration_N.json`、三组固定验证视角图、`training_curve.jsonl`、`best_validation.json`、`checkpoint_runtime.json` 和 `runtime.json`。后者将 `gs_seconds`、`intermediate_save_seconds`、`final_save_seconds` 和 `excluded_diagnostics_seconds` 分开，四项合计与训练墙钟闭合。测试指标在 `evaluation/test_N/metrics.json`。

## 5 前 3k 的密集观察

完成 15k 主实验后，复用其相机和初始点云，从第零步重新训练。配置见 [part1-early3k-v1.json](../configs/part1-early3k-v1.json)。前 1k 每 100 步记录一次，之后每 200 步记录到 3k，共 20 个计划节点。学习率、增密、随机种子、输入和数据划分沿用主实验，新增验证保持训练随机状态。

```bash
source scripts/activate.sh
CUDA_VISIBLE_DEVICES= python scripts/p1_early3k_batch.py \
  --config configs/part1-early3k-v1.json --run-id early3k-reproduction \
  --shard-count 1 --shard-index 0 --gpu auto --dry-run

# 核对计划后去掉 --dry-run；每个训练和评估子任务都调用 GPU guard。
```

入口检查对应 15k 训练已完成，并核对相机、点云与数据清单。新模型写入 `outputs/part1-early3k-v1`，不覆盖 15k。公开批次默认执行完整 3k；本次实际运行另观察早期平台：获得至少 100–600 步的验证结果后，若已观察到的最高 PSNR 比 100/200 步中的较好值提高不超过 0.05 dB，则停止该组检查。Re10k 的 VGGT 和 DA3 分别在 600、700 步后停止，最终作为问题分析，未继续加密实验。其余 10 组完整训练到 3k。

完整组分别评估固定 3k，以及 20 个节点中验证 PSNR 最高的模型；测试集不用于选点。两组停止实验只展示已有验证曲线和阶段图，不提供新的 3k 测试值。3k 与 15k 独立训练，曲线分别展示。

训练计时与 15k 使用相同范围。`gs_seconds` 包含输入准备、增密和优化，验证、日志、中途保存与测试排除；最终保存另列。若汇总 3k 总时间，使用**此前实测的初始化时间 + 新实测的 3k 训练 + 最终保存**。初始化没有重跑，这个合计由分项相加获得。

## 6 两个补充部分

Mip360 评估 Counter/Stump 各四方法的 15k 模型，评估时指定 `--iteration 15000`，仅用于质量比较。

参考内参诊断比较 Re10k 的预测 K + 预测位姿，以及参考 K + 预测位姿，两组均评估 15k 检查点。参考 K 在训练前用于反投影预测深度，生成一致点云；深度网络没有加入参考相机条件。

这两部分使用已保存的 15k 模型，来源见公开 `public_data.json` 的 `source_paths`。模型本体不随 Git 分发；公开批次默认运行 12 组主实验，补充部分不纳入统一计时和八节点曲线。

## 7 从结果生成图表

完成公开配置的 12 组主实验后，可直接生成主结果图表：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_report.py \
  --source-root . --config configs/part1-budget15-v1.json --main-only \
  --output-root outputs/part1-budget15-report-main
```

该命令检查 12 组训练与测试、96 个验证节点和计时记录，生成主实验图、`main_summary.csv`、`validation.csv` 与 `public_data.json`。

仅重画数值图无需 GPU、原始图像或模型：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_report.py \
  --redraw-public-data part1/results/budget15/public_data.json \
  --output-root outputs/part1-budget15-redraw
```

这会重画指标、耗时、验证曲线和相机误差等数值图。公开的渲染拼图直接读取 `part1/results/budget15/renders/`、`stages/` 与参考 K 图；重画图表不构成新训练或新的测速。

早期训练的公开数据记录 10 组完整结果和两组停止结果，可单独重画：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_early3k_study_report.py \
  --data part1/results/early3k/public_data.json \
  --output outputs/part1-early3k-redraw
```

该文件包含实际观察到的节点、固定 3k 与验证选点的测试结果、对应 15k 结果和计时。停止组缺少的后续节点保持为空。同视角阶段拼图另见 `part1/results/early3k/held_stages.png`。

拥有完整实验产物时，可使用 [完整结果配置](../configs/part1-budget15-experiment.json) 生成整套报告，其中包括十项补充评估：

```bash
CUDA_VISIBLE_DEVICES= python scripts/p1_budget15_report.py \
  --source-root "$P4_ROOT" --config configs/part1-budget15-experiment.json \
  --output-root outputs/part1-budget15-report
```

配置记录设置与来源路径，完整报告需要 12 组主实验、8 个 Mip360 模型与两组参考 K 结果。脚本核对训练设置、指标均值、八个验证节点与计时，再用已保存的 PNG 制作渲染图。

针对本次改动的 CPU 检查：

```bash
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p 'test_p1_budget15*.py'
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p 'test_p1_early3k*.py'
```

第三方代码、模型、数据与引用见 [third-party.md](third-party.md)。
