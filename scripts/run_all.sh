#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.conda-envs/ic-hw1-cu121/bin/python"
GPU=0
CPU_CORE=""
NUMA_NODE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu|--cpu-core|--numa-node)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
      case "$1" in --gpu) GPU="$2";; --cpu-core) CPU_CORE="$2";; --numa-node) NUMA_NODE="$2";; esac
      shift 2;;
    --resume) shift;;
    --help|-h)
      printf 'Usage: bash scripts/run_all.sh [--gpu ID] [--cpu-core ID] [--numa-node ID] [--resume]\n'
      exit 0;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2;;
  esac
done
[[ -x "$PY" ]] || { printf 'Run bash scripts/setup.sh first.\n' >&2; exit 1; }
for tool in flock numactl; do
  command -v "$tool" >/dev/null 2>&1 || { printf 'Required system command is missing: %s\n' "$tool" >&2; exit 1; }
done
if [[ -z "$CPU_CORE" ]]; then
  CPU_CORE="$("$PY" -c 'import os; print(min(os.sched_getaffinity(0)))')"
fi
BENCH_COMMAND=(numactl --physcpubind="$CPU_CORE")
if [[ -n "$NUMA_NODE" ]]; then
  BENCH_COMMAND+=(--membind="$NUMA_NODE")
fi
"${BENCH_COMMAND[@]}" true
mkdir -p results logs
exec 9>"$ROOT/.run.lock"
flock -n 9 || exit 3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
trap 'rc=$?; printf "{\"exit_code\":%s,\"stage\":\"%s\"}\n" "$rc" "${stage:-setup}" > results/status.json' EXIT
for stage in environment data smoke train prune quantize freeze test benchmark summarize verify; do
  echo "STAGE $stage $(date -Iseconds)"
  if [[ "$stage" = benchmark ]]; then
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${BENCH_COMMAND[@]}" "$PY" -m src.run --stage "$stage" --resume
  elif [[ "$stage" =~ ^(quantize|freeze|test|summarize|verify)$ ]]; then
    CUDA_VISIBLE_DEVICES='' "$PY" -m src.run --stage "$stage" --resume
  else
    "$PY" -m src.run --stage "$stage" --resume
  fi
done
echo ALL_STAGES_COMPLETE
