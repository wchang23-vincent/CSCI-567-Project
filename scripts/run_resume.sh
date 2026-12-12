#!/usr/bin/env bash
# Resume Phase 3 -> 4 after the 2026-11-20 06:25 Windows Update restart (see LOG.md).
#
# Unlike run_remaining.sh this does NOT rerun Phase 2: the condition files in
# artifacts/conditions/ are the ones the finished runs were trained on and must not change.
#
#   1. primary pair (VGG-11/VGG-19) to completion   -- run_main.sh skips anything with done.flag
#   2. early Phase 4 on the primary pair only       -> RESULTS.md + figures, copied to
#                                                      artifacts/early_vgg/ so step 4 keeps them
#   3. secondary pair (ResNet-18/ResNet-50)
#   4. final Phase 4 on everything                  -> RESULTS.md + figures (overwrites step 2's)
#
# Every step is resumable; kill and relaunch at any point.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

banner() {
  echo
  echo "=============================================================="
  echo "$1 $(date '+%Y-%m-%d %H:%M:%S')"
  echo "=============================================================="
}

banner "RESUME: Phase 3 primary pair start"
scripts/run_main.sh

banner "Phase 4 (early, primary pair only) start"
if "$PY" -m src.analyze --models vgg11 vgg19; then
  mkdir -p artifacts/early_vgg
  cp RESULTS.md artifacts/early_vgg/RESULTS.md
  cp figures/*.png artifacts/early_vgg/ 2>/dev/null
  echo "early results copied to artifacts/early_vgg/"
else
  echo "early Phase 4 failed; continuing with the secondary pair. Rerun with: $PY -m src.analyze --models vgg11 vgg19"
fi

banner "Phase 3 secondary pair start"
scripts/run_main.sh --with-secondary

banner "Phase 4 (final, all pairs) start"
"$PY" -m src.analyze || echo "final Phase 4 failed; runs are intact, rerun with: $PY -m src.analyze"

echo "=== ALL DONE $(date '+%Y-%m-%d %H:%M:%S') ==="
