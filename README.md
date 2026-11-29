# 智能计算系统

## 作业介绍

第一次实验作业：神经网络构建、训练、参数量化和稀疏化。

基于完整 MNIST 数据集，构建含两层卷积和两层全连接的 CNN，完成网络训练、Dropout、非结构化剪枝、结构化剪枝、INT8 静态训练后量化及剪枝与量化组合实验。使用 PyTorch 构建和训练网络，使用 Torch-Pruning 完成结构化剪枝，使用 PyTorch 量化接口完成 INT8 PTQ。

官方训练集划分为 50,000 张训练图像和 10,000 张验证图像，另有 10,000 张独立测试图像。采用 42、2026、3407 三个随机种子，共比较 16 种模型状态。记录准确率、稀疏率、参数量、计算量、模型文件大小、单样本延迟和批处理吞吐率，分析不同压缩方法的效果。

## 目录内容

| 路径 | 内容 |
| --- | --- |
| `src/` | 网络定义、数据处理、训练、剪枝、量化、评测、统计与绘图代码 |
| `configs/experiment.json` | 数据划分、随机种子、训练预算与压缩设置 |
| `scripts/` | 环境安装、实验调度、Python 运行入口、完整性校验和报告材料导出 |
| `tests/` | 网络参数与维度、剪枝依赖、稀疏掩码和模型导出检查 |
| `data/` | 完整 MNIST 原始文件、固定划分索引及标准化统计量 |
| `runs/<方法>/<种子>/` | 训练记录、检查点、指标和逐样本测试预测 |
| `artifacts/<种子>/` | 48 个 FP32/INT8 部署模型 |
| `results/` | 原始计时、完整结果表、图表、验证记录和文件校验清单 |
| `logs/` | 实验运行日志与执行记录 |
| `report/` | 最终 LaTeX 源码、图表、数值材料和 PDF 报告 |
| `requirements-lock.txt` | Python 依赖的精确版本 |
| `conda-explicit.txt` | Conda 软件包版本快照 |

## 跨平台复现指令

### 1. 准备新环境

Linux 可直接在终端运行；Windows 使用 WSL2 Ubuntu，在其终端运行相同指令。完整训练需要可用的 NVIDIA GPU，INT8 评测使用 x86 CPU。

Windows 可在管理员 PowerShell 中安装并启动 WSL2 Ubuntu，安装后按提示重启并完成初始化：

```powershell
wsl --install -d Ubuntu
wsl -d Ubuntu
```

参见 [WSL 安装说明](https://learn.microsoft.com/en-us/windows/wsl/install)及 [WSL CUDA 支持](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)。

在 Linux 或 WSL2 Ubuntu 中安装并初始化 [Conda](https://www.anaconda.com/docs/getting-started/installation)，准备系统工具后获取项目。私有仓库需使用具有访问权限的 GitHub 账号认证：

```bash
sudo apt-get update
sudo apt-get install -y git numactl util-linux
conda --version
git clone https://github.com/chocoeatlate/intelligent-computing-system.git
cd intelligent-computing-system
bash scripts/setup.sh
```

安装脚本创建 Python 3.11 独立环境，并按精确依赖文件安装 PyTorch 2.5.1+cu121、torchvision 0.20.1、Torch-Pruning 1.5.1 等软件。PyTorch 安装方式见[官方版本说明](https://docs.pytorch.org/get-started/previous-versions/)。

### 2. 校验数据、模型与已有结果

```bash
bash scripts/python.sh scripts/verify_repository.py
bash scripts/python.sh -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' bash scripts/python.sh -m src.run --stage verify
```

文件校验检查 MNIST 官方 MD5、原始文件与解压内容、文件 SHA-256、48 个部署模型、各模型的 10,000 条测试预测及报告材料；单元检查验证网络和剪枝的不变量；最后一条命令分别启动独立进程，检查各部署模型的重载输出。

重新计算完整测试集指标并生成汇总表和图像：

```bash
CUDA_VISIBLE_DEVICES='' bash scripts/python.sh -m src.run --stage test
CUDA_VISIBLE_DEVICES='' bash scripts/python.sh -m src.run --stage summarize
bash scripts/python.sh scripts/finalize.py
bash scripts/python.sh scripts/verify_repository.py
```

### 3. 从头训练、剪枝与量化

在仓库根目录执行以下指令，将源码和数据解包到一个尚不存在的新目录，单独生成本次复现的训练与评测结果：

```bash
REPRO_DIR="../intelligent-computing-system-reproduction"
mkdir "$REPRO_DIR"
git archive HEAD .gitattributes .gitignore README.md src configs scripts tests data report requirements-lock.txt conda-explicit.txt | tar -x -C "$REPRO_DIR"
cd "$REPRO_DIR"
bash scripts/setup.sh
mkdir -p logs
bash scripts/run_all.sh --gpu 0 > logs/run.log 2>&1
bash scripts/python.sh scripts/finalize.py
bash scripts/python.sh scripts/verify_repository.py
```

`--gpu 0` 表示当前环境的第一张可见 GPU，可按实际资源调整。脚本自动选择可用 CPU 核心，统一单线程测量各模型，支持通过 `--cpu-core` 指定核心；完整选项见 `bash scripts/run_all.sh --help`。

阶段依次为 environment、data、smoke、train、prune、quantize、freeze、test、benchmark、summarize、verify。基线和 Dropout 各训练 8 轮，继续训练对照及剪枝微调各训练 3 轮。模型按验证集选择，最终统一遍历测试集；单样本和 batch=128 性能分别测量。

完整结果见 `results/summary.csv` 和 `results/model_metrics.csv`，数值摘要见 `results/report_summary.json`。LaTeX 编译方式见 `report/README.md`，报告材料导出用法可运行 `bash scripts/python.sh scripts/export_report.py --help` 查看。
