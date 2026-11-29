#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.conda-envs/ic-hw1-cu121/bin/python"
if [[ ! -x "$PY" ]]; then
  printf 'Project environment is missing. Run bash scripts/setup.sh first.\n' >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
cd "$ROOT"
exec "$PY" "$@"
