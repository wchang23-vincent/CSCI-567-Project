# STATUS.md

Last updated: 2026-11-20 04:20.

**Phase 0 is complete. E = 100 is frozen. Phase 1 is training now** (launched 04:16:57,
detached, logging to `runs/phase1.log`; expected to finish around 04:55).

---

## Phase 0 — complete

| Item | State | Detail in |
|---|---|---|
| 1. `nvidia-smi`, Python, disk | done | `LOG.md` 02:15 |
| 2. venv + pinned `requirements.txt` | done | `LOG.md` 02:15 |
| 3. network check | done — **no manual downloads needed** | `LOG.md` 02:15, 04:10 |
| 4. label-errors repo → 54 test-set errors | done | `LOG.md` 02:20 |
| 5. CIFAR-10H shape + agreement rate | done | `LOG.md` 02:24 |
| 6. pipeline + timing run → **E = 100** | done | `LOG.md` 02:30, 04:10 |

### Environment

- Native Windows 11 (10.0.26300). **WSL2 is not installed**, so everything runs on native
  Windows; long jobs launch detached (`scripts/launch_background.ps1`, or `nohup` which
  Git-Bash does provide here) instead of relying on a Unix shell.
- RTX 3090 24 GiB, driver 610.88, capability 8.6, bf16 supported. The GPU also drives the
  desktop (WDDM) with ~1.4 GiB already in use, so ~23 GiB is usable.
- Python 3.14.7, torch 2.11.0+cu128, torchvision 0.26.0+cu128, cuDNN 9.19.0, numpy 2.5.4,
  cleanlab 2.9.0, scikit-learn 1.9.1, scipy 1.18.1. All pinned in `requirements.txt`.
- Disk: 212 G free.

### Key counts (all verified against the real dataset)

| Quantity | Value |
|---|---|
| CIFAR-10 test examples cleanlab flagged and sent to MTurk | 275 |
| human-confirmed label errors = **slice (b)** | **54** (matches the paper) |
| flagged but not confirmed (majority stood by the given label) | 221 |
| slice (a), correctly labeled | 9946 |
| slice (b) with a single corrected label | **36** |
| slice (b) with no single corrected label | 18 (9 "neither", 4 multi-label, 5 ties) |
| CIFAR-10H `argmax` agreement with original test labels | **99.21%** |
| CIFAR-10H test images with zero human entropy | 4393 |
| torchvision test order == label-errors order | **asserted True** |

The MTurk consensus rule yielding 54 was reconstructed by enumerating six candidate rules and
keeping the one that reproduces the paper's published count (`LOG.md` 02:20). Fixed before any
model was trained.

### Timing run (2 epochs each, batch 512, bf16, channels_last, GPU-resident data)

| model | s/epoch (steady) | first epoch | peak VRAM | params |
|---|---:|---:|---:|---:|
| VGG-11 | **1.52** | 21.8 s | 0.90 GiB | 9.2 M |
| VGG-19 | **2.83** | 4.5 s | 1.37 GiB | 20.0 M |
| ResNet-18 | **4.25** | 11.0 s | 1.56 GiB | 11.2 M |
| ResNet-50 | **14.33** | 29.3 s | 6.71 GiB | 23.5 M |

Augmentation runs at 1.32 M images/s (~38 ms per 50 k epoch), so the CPU is never the
bottleneck. Peak VRAM 6.71 GiB worst case — the recipe needs no change for the A100.

### Projected GPU-hours vs the 36 h cap

| E | Ph2 CV | Ph1 VGG | Ph3 VGG (40 runs) | **primary total** | + ResNet pair | fits 36 h? |
|---:|---:|---:|---:|---:|---:|---|
| 40 | 0.19 | 0.05 | 0.93 | **1.16** | 5.33 | yes / yes |
| 60 | 0.28 | 0.07 | 1.39 | **1.75** | 8.00 | yes / yes |
| 80 | 0.38 | 0.10 | 1.85 | **2.33** | 10.67 | yes / yes |
| **100** | **0.47** | **0.12** | **2.32** | **2.91** | **13.34** | **yes / yes** |

**E = 100, frozen in `configs/default.yaml`.** Every candidate E fits the cap with large
margin, so the budget was not the binding constraint; E was chosen against TASK.md's other
criterion, the accuracy targets (ResNet-18 ≥ 94%, VGG-11 ≥ 91%), where more epochs give more
headroom. The whole project including the secondary pair projects to **13.3 h of 36 h**.

Phase 1's `<model>_orig_seed0` runs are bit-for-bit Phase 3's C1 seed-0 cells (same model,
condition, seed, recipe), so `scripts/run_main.sh` will skip them via `done.flag` rather than
retrain them.

---

## In progress

**Phase 1** — VGG-11, VGG-19, ResNet-18, ResNet-50 on C1 `orig`, seed 0, E=100.
Started 04:16:57. At 04:20 VGG-11 was at epoch 38/100 and running at 1.3 s/epoch.
Expected total ~38 min of training. Then `src/evaluate.py --phase1` produces the accuracy
numbers, the prevalence sweep and `figures/phase1_prevalence.png`.

## Not started

- **Phase 2** — the 5-fold ResNet-18 CV, `find_label_issues`, the four conditions, image grids.
- **Phase 3** — 40 primary runs (VGG-11/19 × 4 conditions × 5 seeds), then the secondary
  ResNet pair if the budget allows (it is projected to).
- **Phase 4** — `RESULTS.md` and the figures.

## Open problems

None blocking. Two things were found and handled:

1. **The CIFAR-10 download stalled** at 164.9 / 170.5 MB and hung for ~20 min (torchvision uses
   `urllib` with no read timeout and no resume). Recovered by resuming the same partial file
   with `curl -L -C -` plus a throughput floor; md5 then matched torchvision's expected
   `c58f30108f718f92721af3b95e74349a` exactly. **If the dataset ever needs re-fetching, use the
   curl command in the fallback section below rather than torchvision's downloader.**
2. **The system locale is cp950**, so Python's default text encoding is not UTF-8 and reading
   `configs/default.yaml` crashed with `UnicodeDecodeError`. Every text `open()` in `src/` now
   passes `encoding="utf-8"`, and the phase scripts export `PYTHONIOENCODING=utf-8` /
   `PYTHONUTF8=1` so redirected logs cannot die on a non-ASCII character either.

Worth knowing: the 3090 is shared with the desktop (Chrome, VS Code, a game launcher held
~1.4 GiB). Closing them would make runs somewhat faster and free VRAM, but is not required —
the recipe is sized for 24 GiB and must not change between machines.

## Manual data fallback

Only needed if the dataset has to be re-fetched.

```bash
curl -L -C - --connect-timeout 30 --speed-limit 10240 --speed-time 60 --retry 5 \
  -o external/cifar10/cifar-10-python.tar.gz \
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
md5sum external/cifar10/cifar-10-python.tar.gz   # c58f30108f718f92721af3b95e74349a
.venv/Scripts/python.exe -m src.data             # extracts + asserts test-order alignment
```

The other two inputs are already on disk and need nothing: `external/label-errors`
(main @ `6d5d6b31`) and `external/cifar-10h`.

---

## Exact commands to rerun anything

All from the repo root, with `PY=.venv/Scripts/python.exe`.

```bash
# Phase 0 end to end (idempotent)
scripts/run_phase0.sh
$PY -m src.data            # just the label-error artifacts
$PY -m src.timing          # just the timing run + budget projection

# Phase 1
scripts/run_phase1.sh      # trains the four orig/seed0 runs, skips any with done.flag
$PY -m src.evaluate --phase1

# Phase 2
scripts/run_phase2.sh      # or: $PY -m src.cleanlab_cv ; $PY -m src.build_conditions

# Phase 3 (resumable: skips any run directory with done.flag)
scripts/run_main.sh                     # primary VGG pair, 40 runs
scripts/run_main.sh --with-secondary    # adds the ResNet pair, 80 runs total

# Phase 3 detached so it survives the editor closing
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 \
    -Script scripts/run_main.sh -Log runs/main.log
# progress:  Get-Content runs/main.log -Tail 40
# stop:      Stop-Process -Id (Get-Content runs/main.pid)

# Phase 4
$PY -m src.analyze
```

Redo a single run by deleting just its directory, e.g. `rm -rf runs/vgg11_orig_seed0`, then
rerunning the phase script. Finished runs are never overwritten — `done.flag` is what makes the
loops skip them. Failed runs are kept and appended to `runs/failures.log`.

## GPU-hours used so far

| Item | GPU time |
|---|---|
| smoke tests (forward passes, pipeline, bootstrap) | ~1 min |
| timing run (2 epochs × 4 architectures) | ~2 min |
| Phase 1 (in progress) | ~38 min expected |
| **total so far** | **well under 1 h of the 36 h cap** |
