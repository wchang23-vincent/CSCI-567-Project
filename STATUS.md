# STATUS.md

Last updated: 2026-12-12 01:25.

**Phases 0, 1 and 2 are complete. In Phase 3, the primary VGG pair is done (40/40), and the
early primary-pair `RESULTS.md` and figures were written at 01:16 on 2026-12-12.** The
secondary ResNet pair is training (1/40 done) and runs unattended. The final all-pairs
`RESULTS.md` is expected at ~11:50 on 2026-12-12. Phase 3 had been interrupted by a Windows
Update restart on 2026-11-20 at 06:25 and was resumed on 2026-12-11 at 23:23 (see `LOG.md`).

Live progress: `Get-Content runs/main.log -Tail 40`, or `.venv/Scripts/python.exe scripts/progress.py`.
Stop everything: `Stop-Process -Id (Get-Content runs/main.pid)`.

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
  Windows; long jobs launch detached via `scripts/launch_background.ps1`.
- RTX 3090 24 GiB, driver 610.88, capability 8.6, bf16 supported. The GPU also drives the
  desktop (WDDM) with ~1.4 GiB in use, so ~23 GiB is usable. Peak observed: 6.71 GiB.
- Python 3.14.7, torch 2.11.0+cu128, torchvision 0.26.0+cu128, cuDNN 9.19.0, numpy 2.5.4,
  cleanlab 2.9.0, scikit-learn 1.9.1, scipy 1.18.1. Pinned in `requirements.txt`.
- Disk: 212 G free; the 80 runs need ~36 MB.

### Key counts (verified against the real dataset)

| Quantity | Value |
|---|---|
| CIFAR-10 test examples cleanlab flagged and sent to MTurk | 275 |
| human-confirmed label errors = **slice (b)** | **54** (matches the paper) |
| flagged but not confirmed | 221 |
| slice (a), correctly labeled | 9946 |
| slice (b) with a single corrected label | **36** |
| slice (b) with no single corrected label | 18 (9 "neither", 4 multi-label, 5 ties) |
| CIFAR-10H `argmax` agreement with original labels | **99.21%** |
| CIFAR-10H test images with zero human entropy | 4393 |
| torchvision test order == label-errors order | **asserted True** |

### Timing and the choice of E

| model | s/epoch | peak VRAM | params |
|---|---:|---:|---:|
| VGG-11 | 1.52 | 0.90 GiB | 9.2 M |
| VGG-19 | 2.83 | 1.37 GiB | 20.0 M |
| ResNet-18 | 4.25 | 1.56 GiB | 11.2 M |
| ResNet-50 | 14.33 | 6.71 GiB | 23.5 M |

**E = 100, frozen in `configs/default.yaml` before Phase 3 started.** Every candidate E fit the
36 h cap with large margin (the whole project including the secondary pair projects to
**13.3 h**), so the budget was not the binding constraint and E was chosen for headroom on
TASK.md's accuracy targets instead.

---

## Phase 1 — complete

Seed 0, C1 `orig`, E=100. Runs are in `runs/phase1_<model>_orig_seed0`.

| model | test acc, original labels | TASK.md gate | train acc, own labels |
|---|---:|---|---:|
| VGG-11 | **92.07%** | ≥ 91% ✔ | 99.990% |
| VGG-19 | **93.56%** | — | 99.990% |
| ResNet-18 | **94.86%** | ≥ 94% ✔ | 99.998% |
| ResNet-50 | **94.76%** | — | 99.998% |

Both gates are met, so the pipeline was not debugged further.

| model | acc orig (n=10000) | acc corrected (n=9982) | slice (a) (n=9946) | slice (b) predicts the original wrong label (n=54) | slice (b) mean prob on that label (n=54) |
|---|---:|---:|---:|---:|---:|
| VGG-11 | 92.07% | 92.30% | 92.41% | 29.63% | 0.2698 |
| VGG-19 | 93.56% | 93.77% | 93.89% | 33.33% | 0.3354 |
| ResNet-18 | 94.86% | 95.05% | 95.20% | 31.48% | 0.3329 |
| ResNet-50 | 94.76% | 94.94% | 95.08% | 35.19% | 0.3447 |

**18 of the 54 were excluded** from every corrected-label number (no single corrected label), so
accuracy on corrected labels covers 9982 of 10000. All slice-(b) numbers are **low-n**: one
example moves the 54-example rate by 1.85 pp. These are single seed-0 runs with no error bars —
Phase 3's 5 seeds and the bootstrap are what they become.

**Prevalence sweep** → `figures/phase1_prevalence.png`, `artifacts/phase1_metrics.json`.
16 points from the natural 0.361% (9982 retained) to 15.0% (240 retained), 100 removal draws
each, same draws for every model. Where the smaller model overtakes the larger one:

- **VGG-11 never overtakes VGG-19** anywhere in 0.361–15%; the gap narrows from 1.47 pp to
  1.08 pp but does not close.
- **ResNet-18 and ResNet-50 cross twice**, between 2–3% and between 9–10%, but with gaps under
  0.09 pp — far inside the spread of the draws. ResNet-50 also starts *below* ResNet-18 on the
  full test set (94.76% vs 94.86%), so that pair is not cleanly ordered by capacity.

---

## Phase 2 — complete (2026-11-20 05:31)

5-fold stratified ResNet-18 CV, then `find_label_issues` with defaults: **1322 training
examples flagged (2.64%)**. The sanity gate passed. The four conditions are in
`artifacts/conditions/`, and the inspection grids are in `artifacts/flagged_grid_*.png`.

## Phase 3 — 41/80 runs done, running now

| pair | done | state |
|---|---|---|
| VGG-11 (primary) | 20/20 | done, committed in `7863c58` |
| VGG-19 (primary) | 20/20 | done 2026-12-12 01:16, committed in `e33c99f` |
| ResNet-18 (secondary) | 1/20 | **training now** (`resnet18_orig_seed1`) |
| ResNet-50 (secondary) | 0/20 | queued |

No failed runs (`runs/failures.log` does not exist).

**Early results (primary pair).** `src.analyze --models vgg11 vgg19` ran at 01:16 using all
5 seeds in every cell. It wrote `RESULTS.md`, `figures/main_wronglabel_rate.png` and
`figures/acc_by_ambiguity.png`, and copies are in `artifacts/early_vgg/`. The final
analysis will overwrite `RESULTS.md` and `figures/` with all four models, but the copies in
`artifacts/early_vgg/` will stay.

**Interruption.** On 2026-11-20 at 06:25:05, Windows Update (`MoUsoCoreWorker.exe`) restarted
the machine three epochs into `vgg19_orig_seed0`. There was no error, and no run failed. The
partial run had no `done.flag`, so it was deleted. The machine's sleep settings were not the
cause: on AC, sleep and hibernate are both set to "never". Full diagnosis is in `LOG.md`.

**What is running.** `scripts/run_resume.sh` runs detached, with its PID in `runs/main.pid`.
It does the following in order:

1. ~~the remaining 20 VGG-19 runs~~ (done 01:16);
2. ~~**early Phase 4** on the primary pair~~ (done 01:16; output in `artifacts/early_vgg/`);
3. the 40 ResNet runs (**in progress**);
4. **final Phase 4** on all pairs, which overwrites `RESULTS.md` and the figures.

Unlike `run_remaining.sh`, this script does not rerun Phase 2, so the condition files stay
the same as the ones the finished runs used. Everything is resumable: any run directory with
`done.flag` is skipped. Failed runs are kept and appended to `runs/failures.log`.

## Expected timeline (relaunched 2026-12-11 23:23)

| | |
|---|---|
| VGG-19 (20 runs) done | **01:16 on 12-12 (actual)** |
| early Phase 4 (VGG pair) | **01:16 on 12-12 (actual)** |
| ResNet-18 (20 runs) done | ~03:40 on 12-12 (~7 min/run) |
| ResNet-50 (20 runs) done, final Phase 4 | ~11:50 on 12-12 (~24 min/run) |

**Risk.** Windows Update could restart the machine again, because the 06:25 restart happened
inside the configured active hours (14:00–07:00). No restart is pending right now. Pausing
updates until the run finishes is up to the humans. If it happens again, delete the run
directory that has no `done.flag` and relaunch the same command. Nothing else is lost.

## What the humans still need to do by hand

- **Inspect `artifacts/flagged_grid_*.png`** — four sheets of 25 randomly chosen
  cleanlab-flagged *training* examples (fixed seed 7), each captioned with its given label and
  cleanlab's suggestion. TASK.md asks that these be judged by hand; I have deliberately not
  classified them.
- **Write the analysis and conclusions.** `RESULTS.md` contains numbers, slice sizes and
  low-n flags only, with no interpretation, per the course rules.

## Open problems

None blocking. Four things were found and fixed; all are in `LOG.md` with the diagnosis:

1. **The CIFAR-10 download stalled** at 164.9/170.5 MB and hung ~20 min (torchvision's `urllib`
   has no read timeout and no resume). Recovered by resuming with `curl -L -C -`; md5 then
   matched torchvision's expected checksum. **Use the curl command below if it is ever needed
   again, not torchvision's downloader.**
2. **The system locale is cp950**, so Python's default text encoding is not UTF-8 and reading
   `configs/default.yaml` crashed. Every text `open()` in `src/` now passes `encoding="utf-8"`
   and the phase scripts export `PYTHONIOENCODING`/`PYTHONUTF8`.
3. **The background launcher failed silently.** PowerShell 5.1's `Start-Process` joins an
   `-ArgumentList` array with spaces without re-quoting, so bash got bare words, ran `cd`, and
   exited instantly with zero-byte logs. Fixed by passing one pre-quoted string and using
   `-WorkingDirectory`; the launcher now also verifies the process is alive after 3 s and dumps
   both logs if not. **This is the failure mode to watch for if a future job "starts" and
   produces nothing.**
4. **Four figure layout bugs** (subtitle overflow, colliding tick labels, a legend sitting on an
   error bar, colliding end-of-line labels) found by rendering the figures and looking at them.

Worth knowing: the 3090 also drives the desktop (Chrome, VS Code, a game launcher held
~1.4 GiB). Closing them would free VRAM and speed things up slightly, but is not required.

## Manual data fallback

```bash
curl -L -C - --connect-timeout 30 --speed-limit 10240 --speed-time 60 --retry 5 \
  -o external/cifar10/cifar-10-python.tar.gz \
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
md5sum external/cifar10/cifar-10-python.tar.gz   # c58f30108f718f92721af3b95e74349a
.venv/Scripts/python.exe -m src.data             # extracts + asserts test-order alignment
```

`external/label-errors` (main @ `6d5d6b31`) and `external/cifar-10h` are already on disk.

---

## Exact commands to rerun anything

From the repo root, with `PY=.venv/Scripts/python.exe`.

```bash
# Phase 0
scripts/run_phase0.sh
$PY -m src.data            # label-error artifacts only
$PY -m src.timing          # timing run + budget projection only

# Phase 1
scripts/run_phase1.sh
$PY -m src.evaluate --phase1

# Phase 2
scripts/run_phase2.sh      # or: $PY -m src.cleanlab_cv ; $PY -m src.build_conditions

# Phase 3 (resumable: skips any run directory with done.flag)
scripts/run_main.sh                     # primary VGG pair, 40 runs
scripts/run_main.sh --with-secondary    # adds the ResNet pair, 80 runs total

# Phase 4
$PY -m src.analyze

$PY -m src.analyze --models vgg11 vgg19   # primary pair only

# Resume Phase 3 -> early Phase 4 -> secondary -> final Phase 4, detached (what is running now)
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
    -Script scripts/run_resume.sh -Log runs/main.log

# Everything from Phase 2 onward (reruns build_conditions -- do NOT use once Phase 3 has runs)
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
    -Script scripts/run_remaining.sh -Log runs/main.log -ScriptArgs "--with-secondary"
```

Redo a single run by deleting just its directory, e.g. `rm -rf runs/vgg11_relabel_seed2`, then
rerunning the phase script. Finished runs are never overwritten — `done.flag` is what makes the
loops skip them.

## GPU-hours used so far

| Item | GPU time |
|---|---|
| smoke tests + timing run | ~3 min |
| Phase 1 (4 runs) | 40 min |
| Phase 2 CV | ~28 min |
| Phase 3 so far (VGG-11 ×20, VGG-19 ×20, ResNet-18 ×1) | 2.75 h |
| Phase 3 lost to the 11-20 restart (3 epochs of VGG-19) | ~0.5 min |
| Phase 3 remaining (projected: ResNet-18, ResNet-50) | ~10.4 h |
| **projected total** | **~14.3 h of the 36 h cap** |
