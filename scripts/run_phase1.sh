#!/usr/bin/env bash
# Phase 1: sanity reproduction, seed 0 only, C1 orig.
# These runs ARE Phase 3's C1 seed-0 runs (same model, condition, seed and recipe), so
# scripts/run_main.sh will skip them later via done.flag rather than repeat them.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

for m in vgg11 vgg19 resnet18 resnet50; do
  d="runs/${m}_orig_seed0"
  if [ -f "$d/done.flag" ]; then echo "SKIP $d (done.flag)"; continue; fi
  echo "--- $(date '+%H:%M:%S') RUN $d ---"
  "$PY" -m src.train --model "$m" --cond orig --seed 0 \
    || echo "FAILED $d at $(date '+%Y-%m-%d %H:%M:%S')" | tee -a runs/failures.log
done
echo "=== Phase 1 training done $(date '+%Y-%m-%d %H:%M:%S') ==="
