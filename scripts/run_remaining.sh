#!/usr/bin/env bash
# Phases 2 -> 3 (primary) -> 3 (secondary) -> 4, chained so the remaining ~13 h of GPU work
# runs unattended. Every stage is individually resumable, so this script can be killed and
# restarted at any point.
#
#   scripts/run_remaining.sh                  # Phase 2, primary pair, analysis
#   scripts/run_remaining.sh --with-secondary # also the ResNet pair
#
# Between Phase 2 and Phase 3 there is a sanity gate: if cleanlab flags an implausible number
# of training examples, Phase 3 is NOT started, because ~13 h of training on a broken set of
# conditions is the expensive failure here. The gate only refuses to proceed automatically --
# it never edits anything.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

SECONDARY="${1:-}"

echo "=============================================================="
echo "Phase 2 start $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="
if [ -f artifacts/train_pred_probs.npy ]; then
  echo "artifacts/train_pred_probs.npy exists; skipping the CV (delete it to force a rerun)"
else
  "$PY" -m src.cleanlab_cv || { echo "ABORT: Phase 2 CV failed"; exit 1; }
fi
"$PY" -m src.build_conditions || { echo "ABORT: build_conditions failed"; exit 1; }

echo
echo "--- Phase 2 sanity gate ---"
"$PY" - <<'PYEOF' || exit 1
import json, sys, numpy as np
s = json.load(open('artifacts/flagged_summary.json', encoding='utf-8'))
n, frac = s['n_flagged'], s['flagged_fraction']
print(f"n_flagged = {n}  ({frac:.2%} of the 50k training set)")
ok = True
# cleanlab reports ~5% label errors for the CIFAR-10 train set; anything far outside a wide
# band around that means the CV probabilities or the labels are wrong, not that the data is
# surprising.
if not (500 <= n <= 15000):
    print(f"GATE FAIL: n_flagged={n} outside the plausible band [500, 15000]"); ok = False
sizes = s['condition_sizes']
if sizes['orig'] != 50000 or sizes['relabel'] != 50000:
    print(f"GATE FAIL: C1/C2 must be 50000, got {sizes}"); ok = False
if sizes['remove_flagged'] != sizes['remove_random']:
    print(f"GATE FAIL: C3 and C4 must be the same size, got {sizes}"); ok = False
if sizes['remove_flagged'] != 50000 - n:
    print(f"GATE FAIL: C3 size should be 50000-n_flagged, got {sizes['remove_flagged']}"); ok = False
fl = np.load('artifacts/flagged_idx.npy'); dr = np.load('artifacts/removed_random_idx.npy')
if np.intersect1d(fl, dr).size:
    print("GATE FAIL: C4 dropped a flagged example"); ok = False
if len(dr) != len(fl):
    print(f"GATE FAIL: C4 dropped {len(dr)} but {len(fl)} were flagged"); ok = False
print("GATE PASS" if ok else "GATE FAILED - Phase 3 will not start")
sys.exit(0 if ok else 1)
PYEOF

echo
echo "=============================================================="
echo "Phase 3 start $(date '+%Y-%m-%d %H:%M:%S')  (primary pair first, always)"
echo "=============================================================="
scripts/run_main.sh $SECONDARY

echo
echo "=============================================================="
echo "Phase 4 start $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================="
"$PY" -m src.analyze || echo "Phase 4 analysis failed; runs are intact, rerun with: $PY -m src.analyze"

echo "=== ALL DONE $(date '+%Y-%m-%d %H:%M:%S') ==="
