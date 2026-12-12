# CSCI 567 Final Project — Team 3

Testing the mechanism Northcutt, Athalye & Mueller (2021), *Pervasive Label Errors in Test Sets
Destabilize Machine Learning Benchmarks* ([arXiv:2103.14749](https://arxiv.org/abs/2103.14749))
propose for why higher-capacity models can lose their advantage once test labels are corrected.

**The paper's mechanism (what we test).** Training and test labels come from the same annotation
process, so their errors are correlated. Higher-capacity models fit the annotators' systematic
mistakes in the training labels, and the original test set rewards them for it.

**The alternative.** The larger model is simply better on ambiguous images, not copying
annotator habits.

> **For teammates — read this first.**
>
> - **Read** this README, `STATUS.md` (live progress) and `RESULTS.md` (once it is generated).
>   You do not need to read the code to write the report.
> - **Do not change `configs/default.yaml` or `src/train.py`.** The training recipe is frozen
>   while Phase 3 runs; changing it would make the runs inconsistent and break the results.
> - **To change anything else** (an analysis script, a figure), make a branch and open a pull
>   request. Do not push to `main`.
> - `runs/` holds every finished run's saved test logits, so `python -m src.analyze`
>   recomputes all the numbers without retraining.

**Experiment.** Train a small and a large model on four versions of the CIFAR-10 training set,
then evaluate every model on the CIFAR-10 test set split into the examples Northcutt et al.
found correctly labeled and the ones they found mislabeled.

| Cond | Training set |
|---|---|
| C1 `orig` | original 50k labels |
| C2 `relabel` | cleanlab-flagged examples relabeled to cleanlab's suggested label (same size) |
| C3 `remove_flagged` | flagged examples removed |
| C4 `remove_random` | the same number of **non-flagged** examples removed at random (size control) |

**Pre-registered key statistic.**

```
interaction = (Large − Small)_C1 − (Large − Small)_C2
```

of the original-wrong-label rate on the mislabeled slice, plus the same contrast for C3 vs C4.

> **Course rule.** The code in this repo produces numbers, tables, figures and factual notes
> about what ran. It deliberately contains **no interpretation** of the results — the analysis
> and conclusions are the team's to write.

## Where things are

| Path | What |
|---|---|
| `TASK.md` | the brief this repo implements |
| `LOG.md` | append-only, timestamped record of everything that was done |
| `STATUS.md` | current state: what finished, what didn't, GPU-hours, rerun commands |
| `DEVIATIONS.md` | any change to the plan after Phase 3 started, with the reason |
| `RESULTS.md` | Phase 4 output: every number with its slice size |
| `configs/default.yaml` | the training recipe, fixed for all runs |
| `src/` | the code (see below) |
| `scripts/` | phase drivers |
| `external/` | cloned repos and downloaded data (git-ignored) |
| `artifacts/` | conditions, predicted probabilities, flagged indices, image grids |
| `runs/<model>_<cond>_seed<k>/` | `config.json`, `train_log.csv`, `test_logits.npy`, `done.flag` |
| `figures/` | the three report figures |

### `src/`

| Module | Role |
|---|---|
| `data.py` | CIFAR-10 loading, the GPU-resident input pipeline, label-error bookkeeping |
| `models.py` | CIFAR-style VGG-11/19 (BN) and ResNet-18/50 (3x3 stem, no max-pool) |
| `train.py` | the fixed recipe; one run = one (model, condition, seed) |
| `timing.py` | Phase 0 timing run and the GPU-hour projection that sets E |
| `cleanlab_cv.py` | Phase 2: 5-fold stratified CV to get out-of-sample predicted probabilities |
| `build_conditions.py` | Phase 2: `find_label_issues`, the four conditions, reports, image grids |
| `evaluate.py` | metric definitions over saved logits, plus the Phase 1 prevalence analysis |
| `analyze.py` | Phase 4: `RESULTS.md` and the figures |
| `viz.py` | shared figure styling and the validated colorblind-safe palette |

## Setup

Python 3.14 with CUDA 12.8 wheels; see `LOG.md` for why those versions.

```bash
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
git clone https://github.com/cleanlab/label-errors.git external/label-errors
git clone https://github.com/jcpeterson/cifar-10h.git  external/cifar-10h
```

## Running the phases

This machine is **native Windows with no WSL2**, so long jobs are launched detached via
PowerShell rather than `nohup`. The `.sh` scripts run under Git-Bash and unchanged on Linux.

```bash
scripts/run_phase0.sh                      # env facts, data prep, timing run
.venv/Scripts/python.exe -m src.train --model vgg11 --cond orig --seed 0   # Phase 1
.venv/Scripts/python.exe -m src.evaluate --phase1
scripts/run_phase2.sh                      # confident learning + the four conditions
scripts/run_main.sh                        # Phase 3, resumable (skips done.flag)
.venv/Scripts/python.exe -m src.analyze    # Phase 4
```

Launch Phase 3 so it survives the editor closing:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 `
    -Script scripts/run_main.sh -Log runs/main.log
Get-Content runs/main.log -Tail 40         # check progress
```

`scripts/run_main.sh` is resumable: any run directory containing `done.flag` is skipped, so it
can be killed and restarted without losing or repeating work. Only one training occupies the
GPU at a time.

## Reproducibility notes

- The recipe in `configs/default.yaml` is identical for every model and every condition, and is
  frozen once Phase 3 starts. Changes after that point go in `DEVIATIONS.md`.
- Seed `k` controls weight init, data order and augmentation.
- No early stopping and no checkpoint selection; only the final epoch is evaluated. The test
  set never informs any decision.
- Each run saves its full environment (GPU name, driver, CUDA, cuDNN, torch/torchvision/numpy
  versions, git commit) in `config.json`.
- Test logits are saved, so every metric can be recomputed without retraining.
- Finished runs are never deleted or overwritten; failed runs are kept and noted in `LOG.md`
  and `runs/failures.log`.
