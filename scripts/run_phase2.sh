#!/usr/bin/env bash
# Phase 2: confident learning on the training set.
#   1. 5-fold stratified CV with ResNet-18  -> artifacts/train_pred_probs.npy
#   2. cleanlab.filter.find_label_issues    -> artifacts/flagged_idx.npy
#   3. build the four conditions            -> artifacts/conditions/*.npy
#   4. reports + image grids for human inspection
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
# The system locale here is cp950; force UTF-8 I/O so redirected output never dies
# on a non-ASCII character.
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

if [ -f artifacts/train_pred_probs.npy ]; then
  echo "artifacts/train_pred_probs.npy exists; skipping the CV (delete it to force a rerun)"
else
  "$PY" -m src.cleanlab_cv
fi

"$PY" -m src.build_conditions

echo
echo "Phase 2 done. Image grids for hand inspection: artifacts/flagged_grid_*.png"
