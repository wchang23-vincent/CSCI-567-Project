#!/usr/bin/env bash
# Phase 0: environment facts, data preparation, and the timing run.
#
# Runs under Git-Bash on native Windows (this machine has no WSL2) and unchanged on Linux.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python           # Linux/WSL layout
# The system locale here is cp950; force UTF-8 I/O so redirected output never dies
# on a non-ASCII character.
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

echo "=== versions ==="
"$PY" - <<'PYEOF'
import sys, torch, torchvision, numpy, cleanlab
print("python     ", sys.version.split()[0])
print("torch      ", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("numpy      ", numpy.__version__)
print("cleanlab   ", cleanlab.__version__)
print("gpu        ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
PYEOF

echo
echo "=== download CIFAR-10 (no-op if already present) ==="
"$PY" - <<'PYEOF'
from torchvision.datasets import CIFAR10
CIFAR10("external/cifar10", train=True, download=True)
CIFAR10("external/cifar10", train=False, download=True)
print("CIFAR-10 ready")
PYEOF

echo
echo "=== build test-set label-error artifacts ==="
"$PY" -m src.data

echo
echo "=== timing run: 2 epochs of each architecture ==="
"$PY" -m src.timing

echo
echo "Phase 0 done. See STATUS.md for the timing table and the epoch-budget decision."
