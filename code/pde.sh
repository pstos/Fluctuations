#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/out" "$ROOT/logs"

export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1   # prints flush to logs

START="${1:-1}"
END="${2:-8}"

MAXJ=8
count=0

for run in $(seq "$START" "$END"); do
  echo "[PDE] launching run=$run"
  python3 -u "$ROOT/code/pde.py" --run "$run" > "$ROOT/logs/pde${run}.out" 2> "$ROOT/logs/pde${run}.err" &
  count=$((count+1))
  if [ "$count" -ge "$MAXJ" ]; then
    wait
    count=0
  fi
done

wait
echo "[PDE] runs $START..$END done"