#!/usr/bin/env bash
set -euo pipefail
ROOT='/mnt/sdb/xy/智能计算系统'
cd "$ROOT"
PY="$ROOT/.conda-envs/ic-hw1-cu121/bin/python"
GPU=1
while [ $# -gt 0 ]; do case "$1" in --gpu) GPU="$2";shift 2;; --resume) shift;; *) exit 2;; esac; done
exec 9>"$ROOT/.run.lock"
flock -n 9 || exit 3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
trap 'rc=$?; printf "{\"exit_code\":%s,\"stage\":\"%s\"}\n" "$rc" "${stage:-setup}" > results/status.json' EXIT
for stage in environment data smoke train prune quantize freeze test benchmark summarize verify; do
  echo "STAGE $stage $(date -Iseconds)"
  if [ "$stage" = benchmark ]; then
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 numactl --physcpubind=2 --membind=0 "$PY" -m src.run --stage "$stage" --resume
  elif [[ "$stage" =~ ^(quantize|freeze|test|summarize|verify)$ ]]; then
    CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage "$stage" --resume
  else
    "$PY" -m src.run --stage "$stage" --resume
  fi
done
echo ALL_STAGES_COMPLETE
