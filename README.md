# 智能计算系统

第一次实验作业：神经网络构建、训练、参数量化和稀疏化。

使用 MNIST 手写数字分类数据和两层卷积、两层全连接的小型 CNN，完成 FP32 基线训练，比较 Dropout、全局 L1 非结构化剪枝、结构化输出通道/隐藏单元剪枝、INT8 静态训练后量化，以及结构化剪枝与量化组合。实验使用三个训练种子；GPU 只用于训练/微调，所有部署精度和性能统一在服务器 CPU 上评测。

原题和工具依据来自本地作业 PPT：Torch-Pruning 用于结构化剪枝，Brevitas 的 PTQ/QAT 介绍作为量化选型参考。本工程采用 PyTorch 原生 CPU INT8 后端完成真实量化执行。完整方案见 `plan.md`。

## 目录

- `src/`：模型、数据、训练、剪枝、量化、评估、统计与绘图代码。
- `configs/experiment.json`：固定数据划分、随机种子、训练和压缩设置。
- `scripts/`：环境建立、串行实验、报告材料导出入口。
- `tests/`：影响实验结论的关键不变量检查。
- `data/`：MNIST 文件、划分索引和只用训练集估计的归一化统计。
- `runs/<方法>/<种子>/`：训练历史、指标、逐样本预测、训练检查点。
- `artifacts/<种子>/`：可独立重载的 FP32/INT8 部署模型。
- `results/`：环境与验证记录、原始计时、汇总结果、图表。
- `logs/`：安装/运行日志、执行记录。
- `.conda-envs/`、`.conda-pkgs/`、`.pip-cache/`：本项目隔离环境及安装缓存，Git 忽略，可重建。
- `report_bundle/`：供本地 LaTeX 使用的导出材料，Git 忽略派生副本。

## 环境

Ubuntu 20.04，Python 3.11，PyTorch 2.5.1 + cu121，torchvision 0.20.1，Torch-Pruning 1.5.1。GPU 为单张 RTX 4090；CPU 为 Xeon Platinum 8352V。实际版本和硬件快照见 `results/environment.json`，精确依赖见 `requirements-lock.txt` 和 `conda-explicit.txt`。

## 复现

连接服务器并进入项目（现有实验结果不能通过重复清理来续跑）：

```bash
ssh mastlab8_jump1
cd '/mnt/sdb/xy/智能计算系统'
```

全新目录中建立项目环境：

```bash
bash scripts/setup.sh
```

检查 GPU 资源，选择一张空闲卡；下面以物理 GPU 1 为例：

```bash
nvidia-smi
# 使用 tmux，SSH 断线后任务继续运行
# 同名 session 存在时应检查原任务，不重复启动
tmux new-session -d -s xy_ic_hw1 'bash scripts/run_all.sh --gpu 1 --resume > logs/run.log 2>&1'
tail -f logs/run.log
```

按阶段运行时（例如只重新生成表图）：

```bash
PY="$PWD/.conda-envs/ic-hw1-cu121/bin/python"
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage summarize
CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage verify
"$PY" scripts/export_report.py --root "$PWD" --output "$PWD/report_bundle/report"
```

阶段顺序：environment、data、smoke、train、prune、quantize、freeze、test、benchmark、summarize、verify。训练保存完整 epoch 检查点；`--resume` 继续匹配配置的任务。若主动更改配置，需要使用新的实验目录或明确重跑受影响阶段。CPU 性能测量固定单线程和 CPU/NUMA 亲和性，详见 `scripts/run_all.sh`。不得用 GPU FP32 时间与 CPU INT8 时间直接计算加速比。

## 结果口径

- 官方训练集划分为 50,000 训练、10,000 验证；官方测试集 10,000，验证选择完成后统一测试。
- 三个种子为 42、2026、3407，共 16×3 个模型状态。
- 准确率以百分数报告，差值使用百分点；跨种子均值和样本标准差。
- 零权重比例、结构参数量、密集 MACs、实际部署文件大小分别统计。
- 主性能测试为服务器 CPU 单线程，batch=1/128，预热和重复测量。
- 所有结果来自程序实际执行；正式完成后的摘要和推荐配置由 `results/report_summary.json` 与 `results/selection.json` 给出。

LaTeX 报告在本地编写，按“题目、算法理论、代码介绍、实验结果分析、自己的见解”五部分组织。工程上传 GitHub 时保留代码、数据、模型与结果，排除可重建的 conda 安装目录和下载缓存；仓库保持私有。

## 本次实际结果

| 配置 | 测试准确率/均值 | 文件/KiB | 单样本延迟/ms | batch=128 吞吐/图每秒 |
| --- | ---: | ---: | ---: | ---: |
| B | 99.057% | 811.125 | 0.2091 | 9,466 |
| U90-FT | 98.960% | 811.125 | 0.2090 | 9,318 |
| S50-FT | 98.747% | 206.562 | 0.1297 | 18,058 |
| Q-B | 99.027% | 213.752 | 0.2768 | 28,984 |
| Q-S50 | 98.730% | 61.002 | 0.2613 | 35,013 |

全矩阵结果及标准差见 `results/summary.csv`，逐种子数据见 `results/model_metrics.csv`。Q-S50 文件相对基线压缩约 13.30 倍，批处理吞吐约为 3.70 倍；单样本最快的是 S50-FT，约加速 1.61 倍。非结构化零权重不会自动减少密集文件和密集算子执行开销。Dropout 在本次实验中没有明显的平均测试精度收益。

`results/verification.json` 记录 48 个部署文件的独立进程重载检查通过。`results/manifest.json` 提供数据、模型、结果和源码的 SHA-256。论文以本地编写版本为准，仓库中的 `report/` 为最终报告归档副本。

## 2026-11-29 完整性复核

完整 MNIST 的四个官方 gzip 文件均通过 MD5 校验，解压内容一致，共 70,000 张图像；训练/验证/测试为 50,000/10,000/10,000。24 次训练或微调的 102 个正式 epoch 无缺失或重复，Adam 步数分别为 3,128（8 轮）和 1,173（3 轮）。全部部署权重与最佳检查点一致，48 个模型重新前向计算的准确率、交叉熵和 F1 均与原记录一致，中断恢复未导致结果缺失或变化。详细证据见 `results/review_20261129.json`。

复核脚本只读取数据、检查点并重新评估模型，不更新模型参数：

```bash
CUDA_VISIBLE_DEVICES='' .conda-envs/ic-hw1-cu121/bin/python -m scripts.audit_coursework
.conda-envs/ic-hw1-cu121/bin/python scripts/finalize.py
```

PPT 的工具参考在报告中逐项对应：实际使用 PyTorch 和 Torch-Pruning；Brevitas 的 PTQ/QAT、Keras 的高层 API 与 Colab 的算力平台作为方法与工具选型参考。报告正文保留题目、算法理论、代码介绍、实验结果分析、个人见解五部分。
