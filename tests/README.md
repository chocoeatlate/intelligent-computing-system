关键检查：掩码模型导出的实验文件名保持正确；网络参数和输出维度、结构化裁剪后依赖维度、非结构化 mask 在更新后保持零值。正式 smoke 还验证小样本过拟合及四个核心 INT8 层执行；verify 阶段对 48 个部署文件逐个启动独立 CPU 进程，检查重载输出一致。

运行：`OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' .conda-envs/ic-hw1-cu121/bin/python -m unittest discover -s tests -v`
