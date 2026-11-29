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
| `report/` | 实验报告及配套图表、数值材料 |
| `requirements-lock.txt` | Python 依赖的精确版本 |
| `conda-explicit.txt` | Conda 软件包版本快照 |

## 复现指令

Linux 或 Windows WSL2 下执行，需具备私有仓库访问权限：

```bash
git clone https://github.com/chocoeatlate/intelligent-computing-system.git
cd intelligent-computing-system
bash scripts/setup.sh
bash scripts/python.sh scripts/verify_repository.py
```

从头训练、剪枝和量化，在仓库根目录执行：

```bash
REPRO_DIR="../intelligent-computing-system-reproduction"
mkdir "$REPRO_DIR"
git archive HEAD src configs scripts tests data report requirements-lock.txt | tar -x -C "$REPRO_DIR"
cd "$REPRO_DIR"
bash scripts/setup.sh
bash scripts/run_all.sh --gpu 0
```

`setup.sh` 自动安装依赖，`--gpu` 按可用 GPU 编号调整。完整结果见 `results/summary.csv`，逐种子结果见 `results/model_metrics.csv`。
