#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/out" "$ROOT/logs"

export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

START="${1:-1}"
END="${2:-8}"

MAXJ=8
count=0

for run in $(seq "$START" "$END"); do
  echo "[NN] launching run=$run"
  python3 "$ROOT/code/nn.py" --run "$run" > "$ROOT/logs/nn${run}.out" 2> "$ROOT/logs/nn${run}.err" &
  count=$((count+1))
  if [ "$count" -ge "$MAXJ" ]; then
    wait
    count=0
  fi
done

wait
echo "[NN] runs $START..$END done"