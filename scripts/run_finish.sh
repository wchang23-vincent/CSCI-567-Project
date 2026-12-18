#!/usr/bin/env bash
# Finish Phase 3 -> 4 after the 2026-12-12 07:29 Windows Update restart (see LOG.md).
# Same as the tail of run_resume.sh, minus the early VGG analysis (already in artifacts/early_vgg/).
# Does NOT rerun Phase 2. Resumable: run_main.sh skips any run directory with done.flag.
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

banner "FINISH: Phase 3 (all pairs, skips finished runs) start"
scripts/run_main.sh --with-secondary

banner "Phase 4 (final, all pairs) start"
"$PY" -m src.analyze || echo "final Phase 4 failed; runs are intact, rerun with: $PY -m src.analyze"

echo "=== ALL DONE $(date '+%Y-%m-%d %H:%M:%S') ==="
