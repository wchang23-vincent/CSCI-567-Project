# STATUS.md

Last updated: 2026-11-20 02:55.

**Phase 0 is in progress.** Items 1–5 are complete; item 6 (the timing run) is blocked on the
CIFAR-10 download, which is still finishing. Nothing from Phase 1 onward has been started, so
**no value of E has been committed yet** and `configs/default.yaml` still holds the placeholder
`epochs: 60`.

---

## What finished

| Phase 0 item | State | Where the detail is |
|---|---|---|
| 1. `nvidia-smi`, Python, disk | done | `LOG.md` 02:15 |
| 2. venv + pinned requirements | done | `requirements.txt`, `LOG.md` 02:15 |
| 3. network check | done — no manual downloads needed | `LOG.md` 02:15 |
| 4. label-errors repo, 54 CIFAR-10 test errors | done | `LOG.md` 02:20 |
| 5. CIFAR-10H, shape + agreement rate | done | `LOG.md` 02:24 |
| 6. training pipeline + timing run | pipeline written & unit-checked; **timing run pending** | below |

### Environment, confirmed

- Native Windows 11 (10.0.26300). **WSL2 is not installed**, so everything runs on native
  Windows; long jobs launch detached via `scripts/launch_background.ps1`
  (`Start-Process -WindowStyle Hidden`) instead of `nohup`.
- RTX 3090, 24 GiB, driver 610.88, compute capability 8.6, bf16 supported. The GPU also drives
  the desktop (WDDM), so ~1.4 GiB was already in use and usable VRAM is ~23 GiB.
- Python 3.14.7, torch 2.11.0+cu128, torchvision 0.26.0+cu128, cuDNN 9.19.0, numpy 2.5.4,
  cleanlab 2.9.0, scikit-learn 1.9.1, scipy 1.18.1.
- Disk: 212 G free on `C:`.

### Key counts derived in Phase 0

| Quantity | Value |
|---|---|
| CIFAR-10 test examples cleanlab flagged and sent to MTurk | 275 |
| of those, human-confirmed label errors = **slice (b)** | **54** (matches the paper) |
| flagged but *not* confirmed (majority stood by the given label) | 221 |
| slice (a), correctly labeled | 9946 |
| slice (b) examples with a single corrected label | **36** |
| slice (b) examples with no single corrected label | 18 (9 "neither", 4 multi-label, 5 ties) |
| CIFAR-10H `argmax` agreement with the original test labels | **99.21%** |
| CIFAR-10H test images with zero human entropy | 4393 |

The MTurk consensus rule that yields 54 was reconstructed by enumerating six candidate rules
and keeping the one that reproduces the paper's published count; the full enumeration is in
`LOG.md` 02:20. This was fixed before any model was trained.

### Pipeline checks already passed

- All four architectures build and run a bf16 `channels_last` forward pass:
  VGG-11 9.23 M params, VGG-19 20.04 M, ResNet-18 11.17 M, ResNet-50 23.52 M.
- GPU input pipeline: output is `channels_last`, centre crop of the padded tensor equals the
  source, flips and crops vary per sample, un-normalization round-trips to 0–255, and
  throughput is **1.32 M images/s** — so augmentation costs ~38 ms per 50 k epoch and the CPU
  can never be the bottleneck.
- LR schedule: linear warmup to 0.2 over the first 5% of steps (294 of 5880 at E=60), then
  cosine to ~1.6e-8 at the last step; verified monotone after warmup.
- Joint bootstrap (seeds × test examples): unbiased against the point estimate, and 10 000
  resamples over the full 10 000-example test set take 1.2 s.
- Every run's `config.json` captures GPU name, driver, CUDA, cuDNN, torch/torchvision/numpy
  versions, platform, hostname and git commit.

---

## What has not finished

1. **CIFAR-10 download.** `external/cifar10/cifar-10-python.tar.gz` is still downloading from
   `www.cs.toronto.edu` (164.9 MB of the expected 170.5 MB at 02:50). The link has been slow
   throughout (~1 MB/s, with stalls). A watcher is running; the timing run starts automatically
   once the archive extracts.
   *If it ultimately fails*, the humans can drop the archive in by hand — see "Manual data
   fallback" below.
2. **Phase 0 item 6 — the timing run**, and therefore the choice of **E**.
3. **Phases 1–4.** Not started.

## Open problems

- Nothing broken. One environment hazard was found and fixed: the system locale is **cp950**,
  so Python's default text encoding is not UTF-8 and reading `configs/default.yaml` crashed with
  `UnicodeDecodeError`. Every text `open()` in `src/` now passes `encoding="utf-8"`, and the
  phase scripts export `PYTHONIOENCODING=utf-8` / `PYTHONUTF8=1` so redirected logs cannot die
  on a non-ASCII character either.
- The 3090 is shared with the desktop (Chrome, VS Code and a game launcher held ~1.4 GiB).
  Timing numbers will reflect those real conditions. Closing those apps before Phase 3 would
  make the runs somewhat faster and free VRAM, but is not required — the recipe is sized for
  24 GiB and must not change between machines.

## Manual data fallback

Only needed if the download never completes. CIFAR-10 is the single file:

- <https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz> (170 498 071 bytes,
  md5 `c58f30108f718f92721af3b95e74349a`)
- Put it at `external/cifar10/cifar-10-python.tar.gz`, then run
  `.venv/Scripts/python.exe -m src.data` — torchvision extracts it and `src/data.py` asserts
  that the test-set order matches the label-errors files.

The other two inputs are already on disk and need nothing:
`external/label-errors` and `external/cifar-10h`.

---

## Exact commands to rerun anything

All from the repo root, with `PY=.venv/Scripts/python.exe`.

```bash
# Phase 0 end to end (idempotent: skips the download if present)
scripts/run_phase0.sh

# just the label-error artifacts
$PY -m src.data

# just the timing run + budget projection
$PY -m src.timing

# Phase 1 (seed 0 only), then its analysis + figure
$PY -m src.train --model vgg11 --cond orig --seed 0
$PY -m src.train --model vgg19 --cond orig --seed 0
$PY -m src.train --model resnet18 --cond orig --seed 0
$PY -m src.train --model resnet50 --cond orig --seed 0
$PY -m src.evaluate --phase1

# Phase 2
scripts/run_phase2.sh          # or: $PY -m src.cleanlab_cv ; $PY -m src.build_conditions

# Phase 3 (resumable; skips any run directory with done.flag)
scripts/run_main.sh                     # primary VGG pair, 40 runs
scripts/run_main.sh --with-secondary    # adds the ResNet pair, 80 runs total

# Phase 3 detached, so it survives the editor closing
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 \
    -Script scripts/run_main.sh -Log runs/main.log
# progress:  Get-Content runs/main.log -Tail 40
# stop:      Stop-Process -Id (Get-Content runs/main.pid)

# Phase 4
$PY -m src.analyze
```

A single run can always be redone by deleting just its directory:
`rm -rf runs/vgg11_orig_seed0` then rerunning `scripts/run_main.sh`. Finished runs are never
overwritten — `done.flag` is what makes the loop skip them.

## GPU-hours used so far

Essentially zero: ~1 minute total, from the forward-pass and pipeline smoke tests. No training
run has been executed yet.
