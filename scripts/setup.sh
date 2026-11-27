#!/usr/bin/env bash
set -euo pipefail
export ROOT='/mnt/sdb/xy/智能计算系统'
export CONDA_PKGS_DIRS="$ROOT/.conda-pkgs"
export PIP_CACHE_DIR="$ROOT/.pip-cache"
ENV_PREFIX="$ROOT/.conda-envs/ic-hw1-cu121"
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  /home/ubuntu/anaconda3/bin/conda create -y -p "$ENV_PREFIX" --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.11 pip
fi
PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.2 scipy==1.14.1 scikit-learn==1.5.2 torch-pruning==1.5.1
"$PY" -m pip check
"$PY" -m pip freeze > "$ROOT/requirements-lock.txt"
/home/ubuntu/anaconda3/bin/conda list -p "$ENV_PREFIX" --explicit > "$ROOT/conda-explicit.txt"
echo SETUP_COMPLETE
