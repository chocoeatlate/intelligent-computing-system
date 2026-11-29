#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CONDA_PKGS_DIRS="$ROOT/.conda-pkgs"
export PIP_CACHE_DIR="$ROOT/.pip-cache"
ENV_PREFIX="$ROOT/.conda-envs/ic-hw1-cu121"
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
  CONDA_CMD="$CONDA_EXE"
elif command -v conda >/dev/null 2>&1; then
  CONDA_CMD="$(command -v conda)"
else
  printf 'Conda is required; initialize Conda or set CONDA_EXE.\n' >&2
  exit 1
fi
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  "$CONDA_CMD" create -y -p "$ENV_PREFIX" --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.11 pip
fi
PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r "$ROOT/requirements-lock.txt"
"$PY" -m pip check
echo SETUP_COMPLETE
