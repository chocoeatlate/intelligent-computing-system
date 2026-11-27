# 智能计算系统第一次实验作业：实验与报告执行计划

> 计划日期：2026-11-27，服务器版修订。当前阶段只完成本地 PPT 读题、远程只读核查和方案设计，尚未清空远程目录、创建环境、下载数据、安装依赖、构建或训练模型、执行剪枝与量化、测量实验性能。
>
> 远程实验主机为 `ssh mastlab8_jump1`，唯一实验根目录为 `/mnt/sdb/xy/智能计算系统`。用户已选择 **单张 GPU 训练，服务器 CPU 量化与统一评测**。新建项目专用 conda 环境，不使用本地或服务器 base 跑实验。本地 `D:\MyDocument\junior1st\智能计算系统\homework\hw1` 只承担本计划和 LaTeX 报告的保存，已有原题 PPT 留作来源，不存放实验代码、数据集、权重或原始实验日志。本文中的结果目标均为预先设定的分析标准，不是已经获得的结果。

## 1. 作业要求与本次选题

### 1.1 作业原题及 PPT 内容

来源为本目录的 `2026 智能计算系统---第一次实验作业 --深度学习训练.pptx`，共 6 页。第 1 页题目为“第一次实验作业：神经网络构建、训练、参数量化和稀疏化”，正文要求为：

> 基于 cifar 或 MNIST 或人脸数据集等图像数据集，或者自选时序数据集（时序预测任务），构建简单的 CNN、RNN/LSTM/GNN、ViT、GAN、AE、Diffusion Model 等网络（任意选择一个即可，或者自选 transformer 网络），进行网络训练，并对网络进行稀疏化（如 dropout、剪枝等）和量化（DNN Quantization）操作。

PPT 要求报告包含：题目、算法理论介绍、代码介绍、实验结果分析、自己的见解。第 2 页提供 CIFAR、MNIST 下载入口；第 3 页介绍 Keras；第 4 页介绍用于结构化剪枝的 Torch-Pruning；第 5 页介绍 Brevitas 与 PTQ/QAT；第 6 页标题为“Goole Colab”，正文重复了 Brevitas 的量化介绍。PPT 没有规定必须使用某个库，也没有规定必须同时完成 PTQ 与 QAT、必须用 GPU、达到某一准确率或压缩率。

PPT 写明“11 月 30 日之前”提交。按本次作业时间安排，内部目标为 **2026 年 11 月 29 日前完成全部文件**；不把“之前”解释为 11 月 30 日结束。提交地址以原 PPT 为准，实验执行范围不包括代发邮件。

用户进一步固定的任务是：**MNIST + 简单 CNN + 网络训练 + 稀疏化 + 量化**；实验全部通过 SSH 在指定服务器目录执行，自己创建 conda 环境，单 GPU 训练、服务器 CPU 评测，报告用 LaTeX 并保存在本地。此修订取代旧计划的“本地 base + CPU 版 torch”要求。

执行全过程仍以本地 PPT 为依据：每个阶段在 `logs/execution.md` 对照第 1.3 节登记“对应 PPT 要求、采用方法、实际产物”。采用 Torch-Pruning 落实第 4 页的结构化剪枝参考；将 Brevitas 的 PTQ/QAT 介绍用于量化方法选型，并解释本次为何使用 PyTorch 原生 CPU INT8 PTQ。Keras 和 Colab 属于参考选项，不因工具出现于 PPT 就同时引入多套训练框架。不能因服务器 GPU 较多而改成大模型任务或省略稀疏化、量化。

### 1.2 选题

**《基于 MNIST 的轻量 CNN 构建与训练：Dropout、剪枝和 INT8 量化的实验比较》**。

任务是将一张 `1×28×28` 灰度手写数字图像分类为 0—9。围绕一个固定的小型 CNN，研究训练期正则化、参数稀疏化、网络结构缩减以及数值精度降低分别带来的影响。

需要回答的问题：

1. 简单 CNN 能否学到有效的数字分类特征，训练过程是否收敛？
2. Dropout 如何影响训练拟合、验证表现和泛化差距？
3. 非结构化剪枝的稀疏率提高后，准确率损失和微调恢复如何变化？
4. 删除通道和隐藏单元后，结构化剪枝能减少多少参数与乘加运算，CPU 延迟如何变化？
5. INT8 静态训练后量化对准确率、实际模型文件大小和 CPU 推理性能有什么影响？
6. 结构化剪枝与量化组合后，在该服务器 CPU 上能得到什么精度与资源消耗的折中？

### 1.3 要求落实表

| 作业要求 | 本次落实方式 | 可核验产物 | 报告位置 |
| --- | --- | --- | --- |
| 构建神经网络 | 明确每层结构、维度、参数量和前向流程 | `src/model.py`、结构表 | 第 1—3 章 |
| 网络训练 | MNIST 训练/验证划分，交叉熵与 Adam，记录学习曲线 | 配置、训练日志、基线权重 | 第 2—4 章 |
| 稀疏化 | Dropout 对照；50%/80%/90% 权重剪枝；25%/50% 结构化剪枝 | 掩码、层结构、剪枝前后和微调结果 | 第 2—4 章 |
| 参数量化 | 卷积层与全连接层 INT8 静态 PTQ | 量化图、权重 dtype、量化参数、可重载模型 | 第 2—4 章 |
| 结果分析 | 精度、稀疏率、参数量、MACs、文件体积、延迟、吞吐率 | 原始记录、汇总表、图 | 第 4 章 |
| 自己的见解 | 从本次数据解释三类技术的作用和实际收益 | 有证据支持的个人判断 | 第 5 章 |
| 工具参考 | 采用 PyTorch 与 Torch-Pruning；说明 Brevitas 的定位和取舍 | 环境记录、参考文献 | 第 2—3 章 |
| LaTeX 报告 | 中文 XeLaTeX，完整源码、图表、参考文献 | `report/main.tex`、`report/main.pdf` | 最终交付 |

### 1.4 最终扣题核查与范围约束

本计划的核心完成链是：**MNIST 手写数字分类 → 构建简单 CNN → 完成训练并分析收敛 → 实施稀疏化 → 实施参数量化 → 依据实测结果解释效果 → 完成五部分 LaTeX 报告**。所有实验都围绕同一任务与同一基础网络，不引入其他数据集或复杂模型。

Dropout、两类剪枝及 INT8 PTQ 直接对应题目内容；继续训练对照、三个随机种子、剪枝前后比较和剪枝加量化组合用于解释这些操作的效果，是本计划的配套设计，不声称它们都是 PPT 强制要求。98% 基线检查线、0.5 pp 精度损失阈值、具体训练轮数和剪枝比例也均为本计划的实验约定，不是课程评分标准。未达到预设折中阈值仍可通过完整实验和真实分析得出有效结论，但不能省略稀疏化或量化操作。

报告正文按第 13 节的五部分组织：第一部分明确写原题、选题和题目分析；第二部分解释实际使用的概念；第三部分讲清代码与实验步骤；第四部分用实测结果给出直接结论；第五部分表达对本次作业的看法，不写后续实验计划。SSH、清理、环境安装、进程锁和文件哈希等内容主要留在执行说明，报告中只保留理解与复现所需的信息，避免运维细节挤占算法和实验分析。计划中的检查要求不需要逐条复制进报告，也不需要反复写限制性声明。

## 2. 服务器核查、目录初始化与独立环境

### 2.1 已核实的信息与尚待验证的部分

2026-11-27 使用本地 SSH 别名成功登录目标服务器，完成以下只读检查：

| 项目 | 实际核查结果 |
| --- | --- |
| SSH 路由 | `mastlab8_jump1` → 跳板 `mastlab@47.116.190.246:5009` → `ubuntu@172.20.91.107:22` |
| 目标机器 | `MastUbuntu`，Ubuntu 20.04.6 LTS，Linux 5.15，x86_64 |
| CPU | 2 路 Intel Xeon Platinum 8352V，72 个物理核、144 个逻辑 CPU |
| NUMA | 节点 0：0—35、72—107；节点 1：36—71、108—143 |
| CPU 能力 | 包含 AVX2、AVX-512、AVX512_VNNI；当前进程允许 CPU 0—143 |
| 内存 | 总计 251 GiB；检查时约 187 GiB 可用 |
| GPU | 8×RTX 4090，每张约 24 GiB 显存 |
| 驱动 | NVIDIA 535.230.02，`nvidia-smi` 显示 CUDA Version 12.2 |
| GPU 占用快照 | GPU 0 有约 18 GiB 的其他任务，GPU 1—7 当时基本空闲；执行时必须重新检查 |
| conda | `/home/ubuntu/anaconda3/bin/conda`，22.9.0；base Python 3.9.13，不用于正式实验 |
| 远程工具 | 已有 `tmux`、`screen`、`numactl`、`taskset`、`rsync`、`curl` |
| 数据盘 | `/mnt/sdb`，ext4，约 7.3 TiB，总剩余约 2.6 TiB |
| 指定根目录 | `/mnt/sdb/xy/智能计算系统`，ubuntu 可写的真实目录，约 200 MiB 旧内容；路径各级未见符号链接，目录下未见独立挂载 |
| 另一个路径 | `/xy/智能计算系统` 不存在。本计划将其视为省略 `/mnt/sdb` 的简称，所有命令仅使用完整根目录 |
| 联网 | 服务器对 conda 官方元数据、PyTorch cu121 索引、PyPI Torch-Pruning、MNIST S3 文件的 HTTP HEAD 检查均返回 200 |
| 本地报告编译 | 已有 `E:\texlive\2026\bin\windows\xelatex.exe` 与 `latexmk.exe` |

这些结果证明连接、资源和下载入口可访问，**不代表新环境已建好或 GPU/INT8 实验已验证**。新环境中的 torch 版本、CUDA 可用性、量化引擎、转换与重载都必须在执行阶段检查。不要把旧本地 `torch 2.14.1+cpu / onednn` 的状态带入服务器方案。

### 2.2 SSH 与凭据使用

本地连接命令为 `ssh mastlab8_jump1`，SCP 使用同一别名并继承 ProxyJump。一级和二级密码已由用户在当前聊天提供，仅在对应主机的交互式密码提示出现时输入；若密钥认证已成功则不额外输入密码。密码不写入 plan、脚本、配置、命令行参数、日志或报告。后续执行优先沿用本机既有 SSH 配置；断线后重连同一别名，不自行重置服务器认证或升级驱动。

### 2.3 正式执行第一步：仅一次清空指定远程目录

**本次规划阶段不执行清理。** 用户已经授权在后续开始实验时清空 `/mnt/sdb/xy/智能计算系统` 内全部旧内容，包括隐藏目录 `.conda-envs`、`.conda-pkgs`；保留根目录本身，不触及 `/mnt/sdb/xy` 的其他目录。清理必须先于新环境、源代码和结果写入，绝不能放入每次运行或 `--resume` 的流程。

执行前检查根目录的 `realpath`、内容清单、所属用户、挂载情况，并检查旧目录中没有仍在运行的进程或打开的实验输出。若发现运行中的旧任务，先弄清其归属与状态，不删除它正在使用的文件。核实路径仍与本计划相符后，一次性执行以下远程 Bash/Python 片段（仅执行实验时使用）：

```bash
cd /home/ubuntu
/home/ubuntu/anaconda3/bin/python - <<'PY'
from pathlib import Path
import os, shutil
root = Path('/mnt/sdb/xy/智能计算系统')
if root.is_symlink() or not root.is_dir() or root.resolve() != root:
    raise SystemExit('根目录校验失败，停止清理')
if os.path.ismount(root):
    raise SystemExit('根目录是挂载点，停止清理')
for current, dirs, files in os.walk(root, followlinks=False):
    for name in dirs:
        child = Path(current) / name
        if not child.is_symlink() and os.path.ismount(child):
            raise SystemExit(f'发现子挂载点，停止清理: {child}')
entries = list(root.iterdir())
print('仅清理以下目录的子项:', root)
for item in entries:
    print(item.name)
for item in entries:
    if item.is_symlink() or not item.is_dir():
        item.unlink()
    else:
        shutil.rmtree(item)
if any(root.iterdir()):
    raise SystemExit('清理未完成')
print('根目录已保留，内容已清空')
PY
```

脚本对符号链接只删除链接，不遍历其外部目标。清理前检查与删除期间不得有其他人同时写入此目录。完成后创建新项目目录，并在 `logs/execution.md` 记录清理完成时间；以后恢复任务只校验项目 manifest 并续跑，不再次清空。

### 2.4 新建 conda 环境与版本选择

环境使用 prefix：`/mnt/sdb/xy/智能计算系统/.conda-envs/ic-hw1-cu121`，conda 下载缓存放在根目录 `.conda-pkgs/`，不修改服务器 base 和其他人的环境。

选择 **Python 3.11、PyTorch 2.5.1 + CUDA 12.1、torchvision 0.20.1、Torch-Pruning 1.5.1**。PyTorch 官方提供这一配套组合；CUDA 12.1 与服务器现有驱动匹配，能避免为本作业升级共享驱动。[R8][R9] `nvidia-smi` 的 CUDA Version 表示驱动能力，不代表本项目安装的 CUDA runtime 版本。使用 wheel 提供的运行时，不需要额外安装系统 CUDA Toolkit。

CUDA 构建的 PyTorch 同时支持 CPU 算子，训练与 CPU 量化共用这一个独立环境，无须再装另一份 CPU torch。固定成熟版本用于可复现的 FX 量化课程实验，不追求最新 API。

执行阶段，在初始化后的服务器目录运行：

```bash
export ROOT='/mnt/sdb/xy/智能计算系统'
export ENV_PREFIX="$ROOT/.conda-envs/ic-hw1-cu121"
export CONDA_PKGS_DIRS="$ROOT/.conda-pkgs"
export PIP_CACHE_DIR="$ROOT/.pip-cache"
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/configs" "$ROOT/scripts"
/home/ubuntu/anaconda3/bin/conda create -y -p "$ENV_PREFIX" python=3.11 pip
export PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install 'numpy==1.26.4' 'pandas==2.2.3' 'matplotlib==3.9.2' 'scipy==1.14.1' 'scikit-learn==1.5.2' 'torch-pruning==1.5.1'
"$PY" -m pip check
"$PY" -m pip freeze > "$ROOT/requirements-lock.txt"
/home/ubuntu/anaconda3/bin/conda list -p "$ENV_PREFIX" --explicit > "$ROOT/conda-explicit.txt"
"$PY" -c "import sys,torch,torchvision; print(sys.executable); print(torch.__version__,torchvision.__version__,torch.version.cuda); print(torch.cuda.is_available()); print(torch.backends.quantized.supported_engines)"
```

执行前记录服务器 base 的版本用于溯源；仅新 prefix 中安装依赖。若 conda 官方源暂时失败，重试或仅为此次命令明确指定可用源，不全局改写共享 `.condarc`。若安装解析发生冲突，先诊断并只在本项目环境内调整；将最终版本与原因写入日志。`pip check` 和后续 smoke 必须通过。Torch-Pruning 依赖失败时按第 7 节用同规则切片实现。

### 2.5 设备和量化后端

- **GPU 训练与微调**：正式启动前查看 `nvidia-smi`，选择一张空闲且无其他计算进程的卡，优先候选物理 GPU 1；设置 `CUDA_VISIBLE_DEVICES` 后，程序内统一使用 `cuda:0`。记录实际 GPU index、UUID、驱动、运行时。只占用一张卡，不终止他人进程，不多卡并行。
- **服务器 CPU**：结构化依赖图/裁剪、部署文件验证、PTQ 校准与转换、最终统一准确率测试和全部主性能评测均在 CPU 上执行。FP32 模型与 INT8 模型在同一 CPU、相同线程与亲和性下比较，不以 GPU FP32 延迟对比 CPU INT8 延迟。
- **量化主后端 `x86`**：新环境安装后检查 supported_engines，并采用 `get_default_qconfig_mapping('x86')` 与 `get_x86_backend_config()`。[R5] 若 `x86` 不可用但 `fbgemm` 可用，则整个量化实验统一切换到 `fbgemm` 和匹配 backend config；不能逐模型选择较快后端。两者都不可用时修复新环境后再执行，不能沿用旧本地 only-onednn 假设。
- **工具对应 PPT**：Torch-Pruning 负责结构化剪枝；PyTorch 自带剪枝负责固定 mask；Brevitas 用作 PTQ/QAT 工具参考，主实验采用实际可执行的 CPU INT8 PTQ，不用 fake-quant 延迟代替真实量化推理。[R3][R4][R4a]
- **报告工具**：远程生成报告所需图表与数值摘要，本地用 XeLaTeX 编写和编译报告。全部实验原始材料留在服务器。

## 3. 数据方案与可重复性

### 3.1 数据划分

- 使用 torchvision 的官方 `MNIST` 数据集接口，数据缓存到项目 `data/`。[R1]
- 原训练集 60,000 张，以固定分层划分种子 `20261127` 分成 **50,000 张训练集、10,000 张验证集**；原测试集 **10,000 张**保留为最终测试集。
- 使用 `StratifiedShuffleSplit`，保存原始索引、各类计数、索引文件校验值，断言训练与验证索引无交集、并集覆盖原训练集。
- 从 50,000 张训练图像中固定分层抽取 **1,024 张校准集**，种子 `20261128`。校准集可以属于训练集，但不能从验证/测试集抽取。
- 另取固定分层 **10,000 张训练评估子集**，种子 `20261129`，专用于以 `eval()` 模式绘制训练拟合曲线；不能把其指标称为完整训练集指标。
- 使用 MNIST 自带文件校验信息并记录下载来源与服务器缓存文件哈希。下载在服务器进行；网络失败时使用 torchvision 当前支持的镜像，不能以随机数据代替正式数据，也不默认把数据缓存转移到本地。

### 3.2 预处理

图像转为 FP32，除以 255 得到 `[0,1]`，再用 **50,000 张训练集**的像素均值和总体标准差进行标准化。均值、标准差写入 `data/splits.json`，验证集、测试集、校准集使用同一组统计量。不使用数据增强，避免增加与压缩无关的变量。

可把标准化后的 MNIST 张量缓存在内存中，所有实验采用一致的数据管线。输入始终是 NCHW 的 `[N,1,28,28]`，标签为 `[N]` 的 `int64`，取值 0—9。

### 3.3 随机性和公平性

- 正式实验使用训练种子 **42、2026、3407**，所有种子共享上述固定数据划分。
- 每个种子统一设置 Python、NumPy、torch 和 `torch.cuda.manual_seed_all`；保存初始化权重，基线和 Dropout 模型从同一份初始权重出发。保存并恢复 CPU/CUDA RNG 状态和 DataLoader generator 状态。
- 数据打乱使用独立 `torch.Generator`，按“训练种子 + epoch”确定顺序，避免 Dropout 消耗全局随机数而改变对照组的批次顺序。
- 单 GPU 训练与训练期间验证统一在 `cuda:0`；CPU 供给线程固定为 4，interop=1，训练 DataLoader 默认 `num_workers=2`、`pin_memory=True`、`persistent_workers=True`，worker 使用固定派生种子。部署 CPU 测试/校准 loader 使用 `num_workers=0`、`pin_memory=False`。不并发训练多个实验。
- 启动 Python 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，设置 `torch.backends.cudnn.benchmark=False`、`cudnn.deterministic=True`、`torch.use_deterministic_algorithms(True)`。关闭 matmul/cuDNN 的 TF32，训练使用 FP32，不启用 AMP 或 `torch.compile`。若确定性检查报错，先定位并选择兼容实现，不能静默关闭后声称完全可复现。
- 所有 GPU checkpoint 的 state_dict 导出 CPU 张量，重载使用明确的 `map_location`。从 CPU 剪枝结果移到 GPU 后再新建微调优化器；PTQ 前复制回 CPU。训练用验证指标与最终 CPU 部署验证指标分别记录；CPU 部署验证用于压缩方案的最终选择，二者微小浮点差异不得混记。
- 每次剪枝都从该种子的同一份基线 checkpoint 深拷贝，不能在 50% 剪枝结果上继续剪到 80% 后当作独立实验。
- 超参数、校准方案和模型选择仅使用训练/验证数据。全部配置冻结后才执行最终测试；测试不参与调参。

## 4. CNN 结构与基线训练

### 4.1 网络结构

采用 `SmallCNN(c1=16,c2=32,hidden=128,dropout_p=0)`：

| 层 | 配置 | 输出形状（忽略 batch） | 可训练参数 |
| --- | --- | --- | ---: |
| 输入 | 标准化 MNIST | `1×28×28` | 0 |
| Conv1 + ReLU | 1→16，3×3，stride=1，padding=1，含 bias | `16×28×28` | 160 |
| MaxPool1 | 2×2，stride=2 | `16×14×14` | 0 |
| Conv2 + ReLU | 16→32，3×3，stride=1，padding=1，含 bias | `32×14×14` | 4,640 |
| MaxPool2 | 2×2，stride=2 | `32×7×7` | 0 |
| Flatten | 从第 1 维展开 | 1,568 | 0 |
| FC1 + ReLU | 1,568→128，含 bias | 128 | 200,832 |
| Dropout | 基线 p=0，对照 p=0.5 | 128 | 0 |
| FC2 | 128→10，含 bias | 10 个 logits | 1,290 |
| 合计 | 两层卷积、两层全连接 | 10 类 | **206,922** |

基线权重元素数（不含偏置）为 **206,736**；偏置为 186。按每个卷积/线性乘加算一个 MAC，单样本约 **1,218,048 MACs**，不把 ReLU、池化、bias 加法、量化转换计入该数。正式代码按各层维度复算并断言相符。

网络不使用 BatchNorm，便于解释结构、裁剪维度及量化。所有 ReLU 使用独立模块且 `inplace=False`；Flatten 不硬编码 batch size；模型构造器允许修改通道数和隐藏单元数。分类损失直接接收 logits，不在前面重复添加 Softmax。

### 4.2 训练配置

| 项目 | 默认值 |
| --- | --- |
| 损失函数 | `CrossEntropyLoss` |
| 优化器 | Adam，lr=0.001，betas=(0.9,0.999)，eps=1e-8，weight_decay=0 |
| Batch size | 训练 128，验证/测试 256 |
| 基线/Dropout 轮数 | 各 8 epochs，所有种子相同 |
| 学习率策略 | `StepLR(step_size=5,gamma=0.5)`，每个 epoch 结束后更新 |
| 检查点选择 | 验证准确率最高；并列选验证交叉熵最低；再并列选较早 epoch |
| 记录内容 | 每轮训练在线损失、训练评估子集 eval 指标、验证指标、学习率、耗时 |
| 检查点 | 最优模型及最后一轮模型；保存训练配置、实际 epoch、随机状态和来源 |

首先运行 seed=42 的 8 轮基线。期望验证准确率达到 **98% 以上**，作为训练实现是否正常的检查线，不作为保证结果。如果未达到：先查归一化、维度、标签、损失、模式切换与优化器更新；无实现问题且仍在稳定改善时，将统一训练预算扩至 **12 轮**，所有种子的基线与 Dropout 同步采用 12 轮。只允许这一次预定扩展，原因记录在执行日志；不通过观察测试集不断调整。

## 5. 正式实验矩阵

以下每一行/每个比例均对 3 个训练种子执行。`B` 表示该种子的验证最优基线。`FT` 表示从剪枝后状态开始，用新 Adam 优化器、lr=0.0001、无 scheduler、相同训练数据微调 **3 轮**；评估 epoch 0 和每轮结果，按同一验证规则从 0—3 轮选择部署 checkpoint。记录最佳轮数，另保留第 3 轮结果以便作固定预算比较。

对照组 C 同样从 B 出发，**重新创建 Adam**，使用与 FT 相同的 lr、其他优化器参数、3 轮预算、批次顺序、派生随机种子和 epoch 0—3 验证选模规则；不沿用 B 的 Adam 动量或学习率调度器。比较额外训练的影响时，同时使用保存的第 3 轮结果，保证固定预算对照清楚。

| ID | 起点与操作 | 训练预算 | 目的 |
| --- | --- | --- | --- |
| B | FP32，p=0 | 8 轮 | 基线准确率与资源开销 |
| D | 同初始权重，p=0.5，仅在 FC1 后使用 | 8 轮 | Dropout 正则化对照 |
| C | B，不剪枝，继续训练 | 与 FT 相同的 3 轮 | 判断收益是否只来自额外训练 |
| U50/U80/U90-before | B，全局 L1 非结构化权重剪枝 50%/80%/90% | 0 | 剪枝即时损失 |
| U50/U80/U90-FT | 对应 before，固定掩码微调 | 各 3 轮 | 稀疏率与恢复能力 |
| S25/S50-before | B，每个目标层删除 25%/50% 的输出通道/隐藏单元 | 0 | 结构缩减的即时影响 |
| S25/S50-FT | 对应 before，微调 | 各 3 轮 | 可直接执行的紧凑 CNN |
| Q-B | B，INT8 静态 PTQ | 无梯度训练 | 单独量化的影响 |
| Q-S25/Q-S50 | 对应 S-FT checkpoint，再做相同 PTQ | 无梯度训练 | 结构化剪枝与量化组合 |

主矩阵每个种子有 **16 个模型状态**，3 个种子共 48 条模型级结果。训练总预算为 `3×(8+8+3+3×3+2×3)=102` 个 epoch；PTQ 另有 9 次校准与转换。若触发基线扩展，训练总预算变为 126 个 epoch。

这些组已经覆盖作业要求和主要结论。默认不加入更多网络、数据集、QAT、4-bit、稀疏专用内核、随机剪枝对照或从头训练的小模型，防止把课程实验扩展成无边界调参。也不把所有方法都叠加到 Dropout 模型上，保留方法作用的可解释性。

## 6. Dropout 与非结构化剪枝执行细节

### 6.1 Dropout

训练时对 FC1 的激活使用 `p=0.5` 的 inverted dropout，即保留概率为 `1-p`，保留激活乘以 `1/(1-p)`；验证和推理使用 `eval()`，此时该层为恒等映射。[R2]

比较 D 与 B 的验证曲线、最终测试准确率以及 `训练评估子集准确率－验证准确率`。在线训练损失受到 Dropout 扰动，单独绘制并明确名称，不能与关闭 Dropout 的验证损失混作相同条件的拟合误差。Dropout 不永久减少模型参数或密集 MACs；推理部署时统一把 Dropout 模块替换为 Identity。

### 6.2 非结构化剪枝

1. 对 `conv1/conv2/fc1/fc2` 的 **weight** 共同使用 `torch.nn.utils.prune.global_unstructured` 和 `L1Unstructured`，按绝对值从小到大删除；bias 不剪。[R3]
2. 每个目标比例独立复制 B。保存 `weight_orig`、`weight_mask`，测量全局和逐层实际零比例。目标比例对应取整后的被掩码权重数，不能用全部参数作分母后仍称为目标权重稀疏率。
3. before 状态立即做验证并留存副本。微调时保留 mask 参数化，确保前向有效权重始终为 `weight_orig×weight_mask`。
4. 微调完成后在部署副本上调用 `prune.remove`，将零值固化，并确认不存在 mask/orig 键；移除 mask 后不继续训练。训练 checkpoint 和部署文件分开保存。
5. 测量使用标准密集 CPU 算子的固化模型。报告“零值增多、非零权重减少”的事实，同时用实测说明文件体积和延迟的变化。

该路线得到数值稀疏但形状不变的模型，参数槽位数和密集 MACs 与 B 相同。不把 `非零比例×MACs` 当作服务器实际计算量，也不把带 mask 的训练 checkpoint 大小作为部署大小。

## 7. 结构化剪枝执行细节

### 7.1 确定性剪枝规则

对原始 B 的 Conv1、Conv2、FC1 分别计算每个输出单元权重的 L1 范数：卷积对该输出通道的全部输入通道与核元素求和，线性层对该输出行求和。每层独立排序，删除得分最低的 r 比例，平分时按原通道编号排序。三个层的待删索引均在任何删除前计算并保存。

- S25 保留 `(c1,c2,hidden)=(12,24,96)`。
- S50 保留 `(8,16,64)`。
- FC2 的输出维度保持 10，只随 FC1 删除相应输入列。
- 这是“每层输出单元裁剪率”，不是整个模型参数减少率；两种比例都要分别报告。

### 7.2 Torch-Pruning 操作

使用 `DependencyGraph` 与 low-level pruning group，使删除严格符合上述规则。对 Conv1、Conv2、FC1 依次操作；每次用当前模型重建依赖图，检查 group 后删除。建图时开启 autograd，模型可处于 `eval()`，不要把建图包在 `no_grad()`/`inference_mode()` 中。每次操作后检查相邻层尺寸和完整前向输出。[R4a]

特别检查 Conv2 通道与 Flatten 后 FC1 输入列的映射：一个 Conv2 输出通道对应连续 49 个输入特征。模块之间的依赖应自动传播，不能仅把某些滤波器置零就标为结构化剪枝。

### 7.3 兼容性备选

若依赖库在新建的服务器环境中不兼容，直接构造小型 `SmallCNN`，用保存的原始保留索引同步切片：

```text
new.conv1.weight = old.conv1.weight[I1, :, :, :]
new.conv1.bias   = old.conv1.bias[I1]
new.conv2.weight = old.conv2.weight[I2, :, :, :][:, I1, :, :]
new.conv2.bias   = old.conv2.bias[I2]
F = 按 I2 的升序拼接每个通道的 [49*c, ..., 49*c+48]
new.fc1.weight  = old.fc1.weight[Ih, :][:, F]
new.fc1.bias    = old.fc1.bias[Ih]
new.fc2.weight  = old.fc2.weight[:, Ih]
new.fc2.bias    = old.fc2.bias
```

索引保持原相对顺序。这是同一剪枝规则的实现替代，报告据实写明使用哪一种。剪枝后必须重新创建优化器；旧优化器包含旧参数引用，不能继续复用。

结构化模型保存构造配置 `c1/c2/hidden`、state_dict 和保留索引，重载时按新结构构造模型，避免只保存 state_dict 却无法确定形状。参数量与 MACs 根据实际新维度重新计算。

## 8. INT8 静态 PTQ 与组合压缩

### 8.1 主路线

对 B、S25-FT、S50-FT 各自复制一份部署模型：

1. 移到 CPU，切换 `eval()`，Dropout 替换为 Identity；保留 FP32 原副本。
2. 设置 `torch.backends.quantized.engine='x86'`，或使用第 2.5 节统一确定的 `fbgemm` 备选。
3. 主路线使用 `get_default_qconfig_mapping('x86')` 和 `get_x86_backend_config()`；备选同时改用 `fbgemm` 的 qconfig/backend config。
4. `prepare_fx(model,qconfig_mapping,example_inputs=(x,),backend_config=...)`，插入 observer 并完成支持的融合。
5. 使用固定的 1,024 张训练校准图像、batch=128，在无梯度模式前向；不进行梯度更新。
6. 使用匹配 backend config 的 `convert_fx` 转换，记录计算图、模块类型、权重 dtype、qscheme、scale、zero_point 和覆盖范围。[R6]
7. 验证输出维度、有限数值、实际量化算子与模型可重载性，再进行正式评估。

预期配置为按输出通道对称的 qint8 权重量化，以及按张量的 quint8 激活量化；以新环境实际 qconfig 为准，记录数值范围。2.5.1 的默认 x86 qconfig 使用 HistogramObserver 和 reduced range，须说明激活使用 8 位存储但有效量化范围受限，不把容器位宽与有效级数混淆。[R5] 主要 Conv/Linear 必须落到 INT8 算子，偏置、输入/输出边界和个别非加权操作可以保留 FP32。若某个 Conv/Linear 回退为 FP32，要在覆盖表列明并先排查，不把仅量化全连接层称为全 CNN INT8。

仿射量化需要在理论中解释：

`q = clamp(round(x/s)+z, q_min, q_max)`，`x_hat = s×(q-z)`。

其中 s 为尺度、z 为零点，讨论舍入、截断、逐张量/逐通道量化和权重/激活的区别。INT8 模型并不意味着所有中间计算和偏置都是 8 位；整数乘加通常采用更宽累加器。

### 8.2 精度诊断和一次预定补救

若量化相对于其直接 FP32 父模型的 **CPU 验证**准确率下降超过 **0.5 个百分点**，先排查量化覆盖、预处理一致性、eval 状态和校准索引，并检查后端与 observer 配置。排除代码错误后，允许将校准量从 1,024 扩至固定的 4,096 张训练图像，两组保持相同 qconfig。

以所有待量化父模型相对掉点的跨种子平均值，在这两种统一校准配置中选择；并列保留 1,024 张方案，不为测试集单独挑选配置。保存默认配置与调整后的对照、选择依据和最终校准索引。校准调整是预先限定的诊断分支，不默认执行 QAT，也不要求强行满足 0.5 pp。

### 8.3 转换失败时的处理顺序

先用同网络随机输入做最小 smoke，定位出错算子及 backend config；可将池化、Flatten 等明确的边界操作留在 FP32，同时保证核心卷积/线性算子实际量化。若 FX 追踪路径失败，可改为同一 CPU 后端的 eager `QuantStub/DeQuantStub`、融合、prepare、convert 流程，维持相同数据与精度设置。

如果服务器新环境的原生 CPU INT8 路线确实不可执行，保存错误和诊断后再调整实现方案；浮点 fake-quant 只能报告量化误差或理论存储，不能当成已完成实际 INT8 延迟实验。不能以 GPU FP16 或仅取整权重代替题目量化目标。

### 8.4 组合顺序与效应拆解

固定执行 **B → 结构化剪枝 → 3 轮微调 → 校准 → INT8**。比较：

- S-FT 对 B/C：结构缩减和额外训练后的综合表现；
- Q-B 对 B：单独量化增量；
- Q-S 对对应 S-FT：在相同紧凑结构上量化的增量；
- Q-S 对 B：端到端组合收益。

不预设剪枝与量化的收益可以直接相乘，也不预设组合一定优于单独量化。

## 9. 统一评估协议

### 9.1 分类效果

所有模型统一在服务器 CPU 上按固定顺序遍历完整测试集，关闭 shuffle 和梯度，使用同一 FP32 预处理。记录 accuracy、平均交叉熵、macro-F1；损失按样本数加权，不能简单平均不等长 batch。保存每张测试图像的真值、预测类别、置信度及样本编号。训练阶段 GPU 验证不充当最终 CPU 测试结果。

主表报告 3 个种子的均值与样本标准差（ddof=1）；另保存全部逐种子结果。差值按同一训练种子的配对差计算再汇总。准确率差用 **百分点（pp）**，如 99% 到 98.5% 为下降 0.5 pp。3 个种子用于观察训练波动，不声称形成大样本显著性检验。

混淆矩阵和错误样例固定展示 seed=42 的 B、Q-B 及选定组合模型；其他种子保留原始预测。分析最常见混淆类别，并按样本编号选取错误示例，避免只展示最符合预想的样例。

### 9.2 结构与存储

每个部署模型必须分别统计：

1. 结构参数槽位总数（包括 bias），量化后按逻辑权重形状计数，不直接依赖 `model.parameters()`，因为量化权重可能被打包；
2. FP32 有效权重非零数、权重稀疏率和逐层分布；INT8 的表示零值满足 `q==zero_point`，如统计需按通道广播零点并与剪枝掩码区分；
3. 参数减少率 `1-P_model/P_B`；
4. 按实际形状计算的密集 MACs，说明量化改变运算位宽而不改变相同结构的 MAC 数；
5. 实际部署文件字节数，统一报告 KiB（1024 字节）；
6. 压缩倍数 `B 文件大小 / 当前模型文件大小`；
7. 理论权重 payload：FP32 每元素 4 字节，INT8 每元素 1 字节，bias、量化 scale/zero_point 另计。

部署文件统一使用最小必要的模型权重、结构、量化重建元数据，不包含优化器、训练日志、剪枝 mask、训练副本或完整预测。训练 checkpoint 单独存放。FX 量化模型优先保存 state_dict 与重建配置，保留 state_dict 的 metadata；重载时构造相同结构和转换图后加载量化状态。保存与重载必须在独立进程验证，固定输入预测一致。若该格式不能可靠重建，则采用同环境已验证的统一可加载格式，并记录格式和开销。

所有用于文件大小比较的模型采用同一类未额外压缩的保存容器。不要对一个模型使用 gzip、另一个不压缩；文件大小不等同于进程峰值内存，报告不以模型文件推导运行内存节省。

### 9.3 CPU 推理性能

- 主测量固定 **1 个 intra-op 线程、1 个 inter-op 线程**；CPU 测量进程设置 `CUDA_VISIBLE_DEVICES=''`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。单独进程启动，本项目计时期间不运行训练任务。报告区分单 GPU 训练与 CPU 推理。
- 服务器有两个 NUMA 节点。主测量在同一节点绑定同一个可用物理核，优先 `numactl --physcpubind=2 --membind=0`，避免使用该核的超线程兄弟 74；先检查该核/兄弟核是否持续高负载。必要时选择同一节点其他空闲物理核并全程固定。若 memory bind 权限不允许，退回 `taskset -c 2` 并记录；全部模型采用同一种方式，不逐模型更换。
- 测量 batch=1 的单请求延迟，以及 batch=128 的批次延迟、每图平均耗时与吞吐率。
- 从固定测试输入中预先准备若干 batch，在计时前完成解码、标准化和加载；模型输入输出仍包含部署所需的量化/反量化边界。
- 统一连续 NCHW 布局，不给某个模型单独开启编译或更换布局；`eval()` + `torch.inference_mode()`，Dropout 为 Identity，非结构化 mask 已移除。
- 每个模型/批次条件先预热 50 次。使用 `torch.utils.benchmark.Timer(...,num_threads=1).blocked_autorange(min_run_time=1.0)`，做 5 轮测量，轮间按固定随机顺序交错模型，保存原始 measurements。[R7]
- 每轮取每次前向的中位耗时，模型/种子级汇报 5 轮中位数和 IQR；跨种子再做相同口径汇总。记录 Timer 的 `number_per_run`，正确换算每次调用时间。
- `吞吐率 = batch_size / batch_latency_seconds`，`加速比 = B 延迟 / 当前模型延迟`，相同 batch 与线程下比较。
- 若计时 IQR/中位数 >10%，在减少后台负载后额外复测一次，保留两次记录；不不断重测直到出现加速。
- 记录 CPU 型号、NUMA/亲和性、线程、后端、节点负载、测量起止时间和可读取的 CPU 频率策略。共享服务器中其他用户的进程继续运行，不通过终止他人任务换取低延迟；噪声超标时按既定规则复测。

吞吐测试的 `batch_latency/128` 是批处理的每图平均成本，不能冒充 batch=1 请求延迟；本实验也不报告服务端并发或端到端应用响应时间。

### 9.4 预先规定的选型规则

预设“低精度损失”标准为相对于 B 的 CPU 验证准确率跨种子平均下降不超过 **0.5 pp**，同时列出各种子的差值。最终部署候选固定为 **B、D、C、U50/U80/U90-FT、S25/S50-FT、Q-B、Q-S25/Q-S50**；每个候选以三个种子的同口径结果参与比较。before 状态用于展示剪枝即时损失，不参与最终方案推荐。最终测试表完整报告所有组，不隐藏未达标组。

在 CPU 验证结果符合标准的候选中，按跨种子平均文件大小、跨种子平均单样本延迟分别选出“实际文件最小”和“batch=1 延迟最低”的配置，同时给出测量波动。若同一配置兼得两项，可推荐为服务器 CPU 部署的折中方案。B 作为参考始终满足相对自身的精度阈值；若没有压缩配置同时达到低损失和实际资源收益，就直接给出精度—资源曲线及损失，不强行推荐压缩模型。阈值、候选集合与排序规则冻结于测试前；延迟名次在计时完成后按已冻结规则生成，不根据最终测试准确率重新调参。

## 10. 代码组织与命令接口

以下新目录和脚本是下一阶段待实现的接口约定，目前仅完成本地计划修订，远程旧目录尚未清理。实验代码直接通过 SSH 在服务器根目录编写/修改，所有执行命令从远程运行；本地不建立实验代码镜像，不以手动 Notebook 单元格作为唯一记录。

```text
服务器 /mnt/sdb/xy/智能计算系统/
├─ plan.md               # 初始化完成后上传的本计划副本
├─ README.md
├─ requirements-lock.txt
├─ conda-explicit.txt
├─ .conda-envs/ic-hw1-cu121/
├─ .conda-pkgs/
├─ .pip-cache/
├─ configs/experiment.json
├─ scripts/
│  ├─ run_all.sh          # 单 GPU 训练、CPU 子阶段、flock 与状态记录
│  └─ export_report.py    # 只导出报告需要的图表、数值摘要和哈希
├─ src/
│  ├─ __init__.py
│  ├─ environment.py     # 环境与随机性记录
│  ├─ data.py            # 下载、分层索引、归一化、loader
│  ├─ model.py           # 可变通道 SmallCNN
│  ├─ train.py           # 基线、Dropout、继续训练和微调
│  ├─ pruning.py         # 固定掩码及结构化剪枝
│  ├─ quantization.py    # x86/fbgemm PTQ、图与 dtype 审计
│  ├─ evaluate.py        # 分类、逻辑参数、零值、MACs
│  ├─ artifacts.py       # 统一保存与重载
│  ├─ benchmark.py       # 独立进程性能评测
│  ├─ summarize.py       # 原始记录汇总、生成表格和作图
│  └─ run.py             # 分阶段入口、断点续跑
├─ tests/test_invariants.py
├─ data/                 # MNIST、划分索引和统计量
├─ runs/<experiment_id>/<seed>/
│  ├─ config.json
│  ├─ history.csv
│  ├─ metrics.json
│  ├─ predictions.csv
│  └─ checkpoints/
├─ artifacts/            # 推理部署文件及加载元数据
├─ results/
│  ├─ environment.json
│  ├─ manifest.json
│  ├─ model_metrics.csv
│  ├─ benchmark_raw.jsonl
│  ├─ summary.csv
│  ├─ selection.json
│  ├─ figures/
│  └─ tables/
├─ logs/execution.md
└─ report_bundle/report/
   ├─ figures/           # 最终 PDF/PNG 图
   ├─ tables/            # 生成的 LaTeX 表
   └─ evidence/          # 紧凑 summary、环境摘要、来源与文件哈希

本地 D:\MyDocument\junior1st\智能计算系统\homework\hw1\
├─ 原始作业 PPT（留作题目来源，不删除）
├─ plan.md
└─ report/
   ├─ main.tex
   ├─ references.bib
   ├─ sections/
   ├─ figures/
   ├─ tables/
   ├─ evidence/          # 仅支持报告数字核对的少量摘要
   └─ main.pdf
```

### 10.1 分阶段命令（全部在 SSH 远程 Bash 中执行）

```bash
export ROOT='/mnt/sdb/xy/智能计算系统'
export PY="$ROOT/.conda-envs/ic-hw1-cu121/bin/python"
cd "$ROOT"
# GPU_ID 取启动前重新核查的空闲物理 GPU 编号；此处 1 仅为优先候选
export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -m src.run --stage environment --config configs/experiment.json
"$PY" -m src.run --stage data --config configs/experiment.json
"$PY" -m src.run --stage smoke --config configs/experiment.json
"$PY" -m src.run --stage train --config configs/experiment.json
"$PY" -m src.run --stage prune --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage quantize --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage freeze --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage test --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 numactl --physcpubind=2 --membind=0 "$PY" -m src.run --stage benchmark --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage summarize --config configs/experiment.json
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage verify --config configs/experiment.json
"$PY" scripts/export_report.py --root "$ROOT" --output "$ROOT/report_bundle/report"
```

`prune` 阶段的模型裁剪先在 CPU 完成，随后按配置移到 GPU 微调。`freeze` 阶段重新统一计算 CPU 验证指标，保存 CPU 校准选择及最终候选集合；正式测试在其后进行。

`configs/experiment.json` 至少明确 `root, env_prefix, seeds, split_seed, calibration_seed, train_device='cuda:0', deploy_device='cpu', quant_backend='x86', cpu_affinity, batch_size, epochs, finetune_epochs, prune_ratios, calibration_size`。设备选择写进配置和 manifest，不依赖“当前默认设备”。

### 10.2 断线续跑与任务状态

创建 `scripts/run_all.sh`，封装上述阶段并实现 `set -euo pipefail`、项目文件锁 `flock`、逐阶段退出码、时间戳日志与 `status.json`。GPU 编号通过 `--gpu` 传入；CPU 阶段清空 CUDA_VISIBLE_DEVICES，benchmark 独立按指定 CPU 亲和性启动。脚本不包含清理命令。

```bash
cd '/mnt/sdb/xy/智能计算系统'
tmux new-session -d -s xy_ic_hw1 "bash scripts/run_all.sh --gpu 1 --resume"
tmux list-sessions
tail -n 60 logs/run.log
# 需要查看实时进度时
tmux attach-session -t xy_ic_hw1
# 用 Ctrl-b 再按 d 退出查看，保留任务运行
```

如同名 session 已存在，先检查它的状态，不重复启动。SSH 断线后重新 `ssh mastlab8_jump1` 查看日志/status 或附着原 session；session 消失时先检查退出码和锁，再决定 `--resume`。

`run.py` 支持 `--stage all --resume`，其行为必须与分阶段脚本一致。只跳过有完整成功标记且输入/config/source hash 匹配的阶段；不能因为已有一个 `.pt` 文件就跳过失败任务。训练每个 epoch 原子保存 checkpoint（临时文件写完后 rename），包括模型、优化器、scheduler、epoch 和 RNG/generator 状态。中断于 epoch 中间则从上一个完整 epoch 重跑，日志去重。程序每阶段失败退出并保存原因，禁止在汇总时把缺失数据补成 0。

### 10.3 本地仅接收报告材料

清理和创建新项目完成后，可从本地 PowerShell 上传本计划副本；不要在清理前上传以免被删除：

```powershell
Set-Location -LiteralPath 'D:\MyDocument\junior1st\智能计算系统\homework\hw1'
scp '.\plan.md' 'mastlab8_jump1:/mnt/sdb/xy/智能计算系统/plan.md'
```

实验验证成功后，`export_report.py` 从远程结果生成 `report_bundle/report/`，包含最终图表、LaTeX 表、精度/效率摘要、精简环境记录、指标来源、远程根目录、config/checkpoint hash 和交付文件 SHA-256 清单。**不包含 MNIST、模型权重、完整逐样本预测、训练日志或实验源码。**

本地下载、编写和编译报告：

```powershell
Set-Location -LiteralPath 'D:\MyDocument\junior1st\智能计算系统\homework\hw1'
scp -r 'mastlab8_jump1:/mnt/sdb/xy/智能计算系统/report_bundle/report' '.'
# 按 evidence 中清单逐项 Get-FileHash -Algorithm SHA256 核对回传文件
# 在本地 report/ 中完成 main.tex、sections/、references.bib
& 'E:\texlive\2026\bin\windows\latexmk.exe' -xelatex -interaction=nonstopmode -halt-on-error -cd report/main.tex
```

SCP 回传目录合并到本地 `report/`，远程 bundle 不放本地手写的章节，避免覆盖正文。若更新图表，只同步明确列出的图表文件并更新证据清单，不同步整个远程实验根目录。论文中的关键代码段通过 SSH 阅读远程源码后写入 LaTeX；本地不另存可运行 `.py` 文件。原始证据和复现实验入口仍由服务器保管，报告附上远程工程位置与运行说明。

模型指标最少包含：`experiment_id, seed, parent_id, checkpoint_hash, config_hash, selected_epoch, train_selection_val_accuracy_gpu, val_accuracy_cpu, test_accuracy_cpu, test_loss, macro_f1, parameter_slots, weight_nnz, weight_sparsity, dense_macs, deploy_bytes, quant_backend, quant_coverage`。计时表通过 experiment_id、seed、batch、threads、CPU 亲和性关联，不能覆盖分类表里的训练信息。manifest 记录主机、Python prefix、GPU UUID、代码/配置 hash 及各阶段成功状态。

## 11. 分阶段执行与通过条件

### 阶段 A：实现与冒烟检查

开始实验时，先完成一次性远程清理、新环境安装与冻结、数据划分和各模块实现。检查 GPU 空闲状态并固定单卡；验证新环境的 CUDA 和 CPU 量化引擎。只运行小规模检查，结果放入远程独立 `smoke/`，不混入正式统计：

- 基线参数数量、输出 shape 与预期相同；单 GPU 前向/反向可执行，损失和梯度均有限，显存使用不超过所选卡容量。
- 对固定 128 个样本做至多 200 个更新，检查能明显过拟合，训练准确率目标 ≥95%；否则先修复数据/训练代码。
- 在副本上执行一次剪枝和微调更新，确认掩码为零位置的有效权重仍为零。
- 结构化模型尺寸正确、输出仍为 10 类，参数量下降。
- 用少量训练图像执行 PTQ smoke，确认核心 INT8 算子真实执行，两个 batch size 均可前向。
- 部署文件在独立 CPU 进程重载后，固定输入输出一致；CPU FP32 容差 `atol=1e-6,rtol=1e-5`，INT8 同构同后端优先检查完全一致，否则记录数值误差并定位。另检查 GPU checkpoint 到 CPU 的映射，CPU/GPU 数值不要求逐位相同。
- smoke 用掉的数据仍属于训练集，不接触正式测试集；smoke 权重不用作 B 的初始化。

### 阶段 B：基线和 Dropout

在单张 GPU 上先完成 seed=42 基线正常性检查，再按固定规则跑齐 3 个种子 B、D。记录首个 epoch 和训练/评估平均耗时，用实际速度估算剩余时间；训练耗时测量在边界调用 CUDA synchronize，避免异步执行低估时间。完成 C 继续训练对照。预计 MNIST 不需要多 GPU，不因 GPU 较快而临时扩大实验矩阵。

### 阶段 C：两类剪枝

从各 B 分支产生所有 U/S 的 before 和 FT；每种比例都保存来源、剪枝索引/掩码、0—3 轮验证曲线。训练结束后生成部署副本并检查其实际结构。

### 阶段 D：PTQ

在服务器 CPU 上完成 Q-B、Q-S25、Q-S50，必要时按第 8 节执行有限校准调整。检查量化覆盖、重载和参数统计，并对全部候选统一计算 CPU 验证指标。此时冻结方法配置、候选清单、CPU 验证选择和代码 hash。

### 阶段 E：统一测试和性能测量

对完整 48 条模型状态统一测试；性能测量至少覆盖全部部署状态，before 状态用于展示损失，其尺寸/延迟也保留记录。所有计时在训练任务结束后串行完成。若发现真实实现错误，记录修复并重跑受影响的全部组，不能只重跑有利组。

### 阶段 F：图表与报告

在服务器从结果文件程序化生成表格和图，经校验后导出报告材料并回传本地，再在本地撰写结果与见解。表内的数值由服务器脚本导出为 LaTeX；正文引用的数据需与回传的同版汇总摘要核对。完成本地编译、视觉检查和服务器上的复现检查。

时间安排以测得的单轮耗时为准。优先完成完整主矩阵和报告，预留至少半天整理、编译与检查；不为额外模型牺牲原题要求。发生耗时偏差优先优化数据缓存和断点续跑，不静默取消种子或对照。

## 12. 必要图表和分析路径

| 图表 | 数据来源与展示内容 | 要回答的问题 |
| --- | --- | --- |
| 表 1 网络结构与参数 | 固定架构及公式核算 | 网络如何构建，参数集中在哪 |
| 表 2 环境与训练设置 | 环境快照、最终 config | 实验如何复现 |
| 图 1 MNIST 样例 | 每类固定取若干张训练图像 | 输入是什么，哪些笔迹相似 |
| 图 2 学习曲线 | B/D 的 eval 训练子集与验证 loss/accuracy，均值±标准差 | 是否收敛，Dropout 的拟合影响 |
| 图 3 非结构化剪枝 | 目标/实际稀疏率、before/FT 准确率、逐层稀疏率 | 冗余、损失与恢复 |
| 图 4 结构化剪枝 | B、S25、S50 的参数、MACs 和准确率 | 结构删减是否有代价 |
| 表 3 完整实验结果 | 48 条逐种子结果汇总，分成精度和效率两张表避免过宽 | 方法间的统一比较 |
| 图 5 压缩与性能 | B/C、D、U-FT、S-FT、Q 系列的文件大小与 batch=1/128 延迟 | 理论减量与实测收益是否一致 |
| 图 6 精度—资源散点 | 文件大小/延迟与准确率，标明方法 | 服务器 CPU 部署的最佳折中在哪里 |
| 图 7 错误分析 | 固定 seed 的混淆矩阵和少量错误样例 | 压缩后的错误集中在哪 |

采用清晰的学术配色、可读字体和单位；误差线说明是跨种子标准差还是计时 IQR。柱状图数值轴从零开始；准确率折线若截断坐标轴需清楚显示范围。正文图优先矢量 PDF，另输出 300 dpi PNG；图中文字与 LaTeX 字号协调。每幅图配解释，避免只堆图片。

结果分析按“现象 → 数值比较 → 机制解释 → 本任务结论”展开：

- B 的训练是否有效，是否出现过拟合或尚未收敛；
- D 相对 B 的变化及其跨种子方向，不预设一定提高准确率；
- U 的高稀疏率是否仍保留分类能力，微调恢复多少，与 C 对照如何；
- S 的形状、参数和 MACs 是否同步缩小，CPU 实测是否受益；
- Q 的真正存储变化与分类误差，INT8 算子的收益是否抵消边界转换开销；
- Q-S 的组合效应及最终选型。

没有加速、某种方法准确率降低、Dropout 改善不明显，都可以构成有效结论。用本次记录解释，不为迎合压缩预期修改统计口径。

## 13. LaTeX 报告内容安排

正文严格保留用户指定的五部分。可有封面、简短摘要、参考文献和代码说明附录，但不以它们替代五章。建议正文约 12—18 页，按实际解释需要调整，不为页数添加空泛内容。

### 第 1 章 题目：原题、选题与分析

准确陈述 PPT 原题、用户限定的 MNIST/CNN 范围和本次题目；说明输入输出、研究问题、实验对照与完成作业四个环节的对应关系。指出本实验兼顾分类效果与 CPU 部署成本。

### 第 2 章 算法理论介绍

所有实际采用的概念都要解释用途、数学含义及代码对应位置。至少覆盖下表；不要只给公式不解释符号。

| 概念组 | 必须说明的内容 |
| --- | --- |
| 数据与任务 | 监督学习、多分类、MNIST、训练/验证/测试集、归一化、batch 与 epoch |
| CNN | 局部感受野、权重共享、卷积核/通道/stride/padding、输出尺寸、ReLU、最大池化、Flatten、全连接、bias |
| 分类与训练 | logits、Softmax 概率、交叉熵、argmax、反向传播、自动微分、小批量梯度、Adam 一二阶矩及偏差修正、学习率调度 |
| 泛化 | 过拟合、验证选模、Dropout 的 Bernoulli 掩码和缩放、train/eval 差异 |
| 剪枝 | L1 幅值判据、全局/逐层、非结构化/结构化、掩码、稀疏率、依赖传播、微调、参数槽位与非零数 |
| 量化 | FP32 与 INT8、权重/激活、scale/zero-point、对称/非对称、逐张量/逐通道、observer/校准、舍入与截断、PTQ、QAT 的简要定位、量化/反量化、算子融合和后端 |
| 评价 | accuracy、交叉熵、macro-F1（precision/recall/F1 的定义）、混淆矩阵、泛化差距、均值/标准差、配对差、pp、MACs、压缩倍数、延迟/吞吐、预热与 IQR |

解释本实验实际使用的优化器和量化设置即可，不需要展开未使用的 Transformer、GAN、Brevitas QAT 或量化专用硬件理论。用一张流程图连接数据、训练、剪枝、微调、量化、统一评估。

### 第 3 章 代码介绍与实验过程

说明远程工程与本地报告的目录分工、关键类和函数、输入输出、配置驱动和种子控制。展示简洁的模型定义、训练循环、固定掩码微调、结构删除与 PTQ 关键代码，解释易出错的维度、CPU/GPU 迁移和模式切换。给出可直接运行的远程命令、环境 prefix、依赖版本、部署保存/重载方式和测试/计时流程。完整代码保留在服务器工程，正文不整页堆无解释的源码。

### 第 4 章 实验结果分析

按第 12 节安排图表和结论。先建立可信基线，再分别分析 Dropout、两类剪枝、量化和组合。清楚说明比较的父模型、训练预算和单位；呈现达标与未达标配置，不使用假设数值或未运行的结果填表。

结论直接落在本次数据，例如“某配置在损失 X pp 的情况下把文件从 A KiB 降至 B KiB，单线程 batch=1 延迟变化 Y%”。不泛泛写“证明所有场景有效”，也不在每段重复无关的限制性声明。

### 第 5 章 自己的见解

写对本次作业各方面的具体看法，不写未来实验计划。可围绕：

1. 小型 CNN 的结构是否与 MNIST 难度匹配，参数分布透露了什么；
2. Dropout 对该数据规模/网络容量是否值得，训练随机失活与部署压缩的区别；
3. 参数冗余和计算冗余是否集中在同一层，为何高稀疏率未必带来 CPU 加速；
4. 结构化剪枝删除整组特征的代价与实际收益；
5. PTQ 的校准、位宽和后端对结果的影响，库接口方便性与部署可执行性之间的关系；
6. 根据实际精度、存储和延迟，自己会为本任务选哪种方案，为什么。

每个判断尽量落到本次一项数值、图表或实现观察。“以后可以尝试更大数据集/更多网络/更多量化位宽”不作为本章内容。

### 排版与编译

采用 `ctexart`（A4、中文字号适中），使用 `amsmath`、`booktabs`、`graphicx`、`siunitx`、`hyperref`；代码用 `listings` 或不依赖 shell-escape 的方案。采用 `biblatex+biber` 或统一的 BibTeX 工具链，引用实际读过的文献和官方文档。

检查公式符号首次定义、图片/表格引用、中文字体、跨页表、宽表和代码溢出。编译成功后逐页检查 PDF 的内容与布局，处理缺字、明显 overfull box、未定义引用和图表截断。正文不能包含待填结果、假图、`TODO` 或编译失败页面。姓名/学号仅从用户提供的信息填写，不虚构。

## 14. 验证清单与最终交付

### 14.1 有意义的自动检查

只为易影响结论的环节编写小型检查：数据划分互斥与可复现；模型参数和输出维度；mask 微调保持零值；结构化删除后的维度依赖；量化覆盖和权重 dtype；保存重载一致；样本加权指标；所有结果与 checkpoint/config hash 关联。检查跑通后不为重复证明简单包装函数而扩充测试。

### 14.2 完成标准

- [ ] MNIST、CNN、训练、稀疏化、量化五个关键词都有真实代码与结果对应。
- [ ] 清理只发生在首次初始化，远程根目录正确，未触及同级其他项目；续跑不会再次清理。
- [ ] 全部实验运行在 `mastlab8_jump1` 的指定目录和新建 conda prefix，单 GPU 训练、服务器 CPU 量化/评测；本地不跑实验。
- [ ] 独立环境版本、GPU/驱动、CPU 亲和性均留档，FP32/INT8 性能比较不跨设备。
- [ ] 固定数据划分、3 个训练种子、独立校准索引和统一预处理完整保存。
- [ ] B、D、C、所有 U/S before/FT、Q-B/Q-S 结果齐全，或真实失败已明确记录并解决到足以完成任务。
- [ ] 区分 Dropout、权重零值、结构减少、位宽降低及实际执行成本。
- [ ] INT8 核心算子真实执行，模型可重载，实际文件大小和 CPU 延迟均有原始记录。
- [ ] 没有用测试集选择超参数，没有把理论估算标作实测收益。
- [ ] 图表和正文数字来自同一份真实汇总数据，结论不超出数据支持。
- [ ] 报告五部分完整，理论解释覆盖实际概念，见解针对本次作业。
- [ ] LaTeX 源码在本地可以编译，PDF 逐页检查通过，远程 README 给出完整复现和断线续跑命令。
- [ ] 本地只接收报告需要的材料和本计划，文件哈希核对通过，原始实验数据/源码/权重留在服务器。

### 14.3 交付物

**本地交付**：本计划、完整 LaTeX 工程、最终 PDF、报告实际引用的图表/数值摘要/来源清单；保留现有原题 PPT。报告五部分要求和“自己的见解不写未来实验安排”的要求不变。

**服务器留存**：可运行源代码、最终配置和独立环境记录、MNIST 缓存、完整原始结果/日志、检查点、部署模型与加载说明、复现 README、执行状态和报告材料导出包。运行成功后不删除这些复现材料，也不回传到本地项目目录。原始证据可通过 SSH 随时读取。

提交报告时不包含 SSH 密码、临时 Office 锁文件或无用缓存。若课程后续明确要求提交源码，在服务器单独打包，交付方式另按要求处理，不自动把整个实验根目录同步到本地。

## 15. 参考资料与使用范围

下列官方来源于规划时查阅；执行时以冻结的服务器环境版本和实测为准。PPT 原题来源为本地作业文件第 1 页，数据和工具推荐来源为第 2—6 页。服务器资源与路径来自 2026-11-27 的 SSH 只读核查，空闲资源需在执行前重新确认。

- **[R1]** [torchvision MNIST 数据集接口](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)：数据读取与下载。PPT 给出的[MNIST 原始入口](http://yann.lecun.com/exdb/mnist/)可作为数据出处，下载采用 torchvision 支持的实际镜像。
- **[R2]** [PyTorch v2.5.1 Dropout 官方源码与说明](https://raw.githubusercontent.com/pytorch/pytorch/v2.5.1/torch/nn/modules/dropout.py)：训练缩放与评估行为。
- **[R3]** [PyTorch Pruning Tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)：掩码参数化、全局剪枝与移除参数化。
- **[R4a]** [Torch-Pruning 官方仓库](https://github.com/VainF/Torch-Pruning)：结构化删除、依赖图和建图时的 autograd 要求。
- **[R4]** [Brevitas 官方仓库](https://github.com/Xilinx/brevitas)：PTQ/QAT 工具定位及其与本次工具选型的关系。
- **[R5]** [PyTorch v2.5.1 qconfig](https://raw.githubusercontent.com/pytorch/pytorch/v2.5.1/torch/ao/quantization/qconfig.py) 与 [x86 backend config](https://raw.githubusercontent.com/pytorch/pytorch/v2.5.1/torch/ao/quantization/backend_config/x86.py)：与冻结版本相符的默认量化配置、支持的数据类型和算子。
- **[R6]** [PyTorch v2.5.1 FX quantization 官方实现与 API 说明](https://raw.githubusercontent.com/pytorch/pytorch/v2.5.1/torch/ao/quantization/quantize_fx.py)：observer、校准准备、prepare/convert 与 backend config。
- **[R7]** [PyTorch Benchmark Utils 文档](https://docs.pytorch.org/docs/2.14/benchmark_utils.html)：CPU 测量方法参考；文档版本与实验冻结版不同，具体签名在远程 2.5.1 环境核实。
- **[R8]** [PyTorch 官方历史版本安装命令](https://pytorch.org/get-started/previous-versions/)：2.5.1、torchvision 0.20.1 和 cu121 配套安装；[Torch-Pruning 1.5.1 发布元数据](https://pypi.org/pypi/torch-pruning/1.5.1/json)：固定剪枝库版本。
- **[R9]** [NVIDIA CUDA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)：驱动与 CUDA runtime 的版本关系。

本次修订未创建服务器新环境、未测试 GPU 算子、未转换量化模型；实际 observer 数值、图转换和算子执行由执行阶段记录。报告涉及 Adam、CNN、Dropout 等理论时补充核实对应原始论文的元数据，不编造引用。本计划不是实验结果报告，不能把硬件/接口可用性核查当成实验已经成功。
