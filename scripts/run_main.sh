#!/usr/bin/env bash
# Phase 3: the main experiment. Resumable -- any run directory that already has done.flag is
# skipped, so this can be killed and restarted at any point without losing or redoing work.
#
# Primary pair (VGG-11 vs VGG-19) runs FIRST and in full, always. The secondary ResNet pair
# only runs when explicitly requested:
#       scripts/run_main.sh                 # primary pair only (40 runs)
#       scripts/run_main.sh --with-secondary # primary, then secondary (80 runs)
#
# Only one training at a time on the GPU: the loop is strictly sequential.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
# The system locale here is cp950; force UTF-8 I/O so redirected output never dies
# on a non-ASCII character.
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

CONDS="orig relabel remove_flagged remove_random"
SEEDS="0 1 2 3 4"
PAIRS="vgg11 vgg19"
if [ "${1:-}" = "--with-secondary" ]; then
  PAIRS="vgg11 vgg19 resnet18 resnet50"
fi

echo "=== Phase 3 start $(date '+%Y-%m-%d %H:%M:%S') ==="
echo "models: $PAIRS"
echo "conditions: $CONDS"
echo "seeds: $SEEDS"

fail=0
for model in $PAIRS; do
  for cond in $CONDS; do
    for seed in $SEEDS; do
      dir="runs/${model}_${cond}_seed${seed}"
      if [ -f "$dir/done.flag" ]; then
        echo "SKIP $dir (done.flag)"
        continue
      fi
      echo "--- $(date '+%H:%M:%S') RUN $dir ---"
      if ! "$PY" -m src.train --model "$model" --cond "$cond" --seed "$seed"; then
        # A failed run is kept, not deleted; it is recorded here and in LOG.md.
        echo "FAILED $dir (exit $?) at $(date '+%Y-%m-%d %H:%M:%S')" | tee -a runs/failures.log
        fail=$((fail + 1))
      fi
    done
  done
done

echo "=== Phase 3 end $(date '+%Y-%m-%d %H:%M:%S'); failed runs: $fail ==="
exit 0
