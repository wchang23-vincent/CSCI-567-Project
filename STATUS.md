# CSCI 567 Final Project — Team 3

Do larger models copy annotators' systematic label errors? We investigate the mechanism proposed by Northcutt, Athalye & Mueller (2021), *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks* ([arXiv:2103.14749](https://arxiv.org/abs/2103.14749)).

- **Paper's mechanism:** Higher-capacity models fit systematic annotation errors in the training labels and repeat those errors on the test set.
- **Alternative hypothesis:** Larger models are simply better at classifying ambiguous images rather than memorizing annotators' systematic mistakes.

## Experiments

### Experiment 1 — Training Label Interventions

Train four model architectures (VGG-11/19 with BN and ResNet-18/50) on four versions of the CIFAR-10 training set, using five random seeds per condition (80 runs).

We measure how often each model predicts the original wrong label on the 54 test images identified as mislabeled under our reconstructed annotation consensus rule.

| Condition | Training set |
|---|---|
| C1 `orig` | Original 50,000 training labels |
| C2 `relabel` | 1,322 Cleanlab-flagged images assigned Cleanlab's suggested labels |
| C3 `remove_flagged` | 1,322 flagged images removed |
| C4 `remove_random` | 1,322 non-flagged images randomly removed (size control) |

**Pre-specified key statistic:** Interaction in the original-wrong-label prediction rate.

```
Interaction = (Large - Small)_C1 - (Large - Small)_C2
```

The same contrast is evaluated for C3 versus C4.

All 80 main training runs are complete. Numerical results are available in [RESULTS.md](RESULTS.md), with visualizations in [figures/](figures/).

### Experiment 2 — Human Annotation Ambiguity

Analyze VGG model behavior on ambiguous CIFAR-10 images using CIFAR-10H human annotation distributions.

### Experiment 3 — Independent VGG Replication

Replicate the VGG model comparison using public checkpoints and independent training runs across five random seeds.

### Experiment 4 — Reproducibility and Human Verification

- **Cross-hardware reproducibility:** Compare original training results on an RTX 3090 with independent reproduction runs on an RTX 3070.
- **Human verification:** Manually inspect 100 Cleanlab-flagged training images to assess the nature of the detected label issues.

## Repository Structure

| Path | Contents |
|---|---|
| `RESULTS.md` | Main experimental results and sample sizes |
| `STATUS.md` | Experiment completion status and environment |
| `LOG.md` | Timestamped experiment execution history |
| `DEVIATIONS.md` | Methodological decisions and departures from the original plan |
| `configs/default.yaml` | Fixed training configuration |
| `src/` | Data processing, models, training, Cleanlab CV, evaluation, and analysis |
| `scripts/` | Experiment execution scripts |
| `artifacts/` | Flagged indices, training conditions, predicted probabilities, and test slices |
| `runs/` | Training configurations, logs, saved predictions, and completion flags |
| `figures/` | Generated experimental figures |
| `external/` | External datasets and repositories (git-ignored) |

## Setup

The main experiments were conducted using Python 3.14, CUDA 12.8, and native Windows with Git Bash.

```bash
py -3.14 -m venv .venv

.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

.venv/Scripts/python.exe -m pip install -r requirements.txt

git clone https://github.com/cleanlab/label-errors.git external/label-errors

git clone https://github.com/jcpeterson/cifar-10h.git external/cifar-10h
```

## Reproduce Results

### Without Retraining

After completing the required environment and data setup, regenerate the main experimental results and figures using the saved predictions:

```bash
.venv/Scripts/python.exe -m src.analyze
```

### Full Experiment Pipeline

Run the following commands in Git Bash using a separate working copy for full retraining:

```bash
# Phase 0: Environment, data preparation, and timing
scripts/run_phase0.sh

# Phase 1: Single-seed sanity runs
scripts/run_phase1.sh

# Phase 1: Label-error prevalence analysis
.venv/Scripts/python.exe -m src.evaluate --phase1

# Phase 2: Cleanlab detection and training conditions
scripts/run_phase2.sh

# Phase 3: Main training experiments (80 runs)
scripts/run_main.sh --with-secondary

# Phase 4: Statistical analysis and figures
.venv/Scripts/python.exe -m src.analyze
```

Training is resumable: completed runs containing `done.flag` are skipped.

Verify that Phase 1 output directories are kept separate from Phase 3 seed-0 runs before starting the main training experiments. See `DEVIATIONS.md` for details.

Do not regenerate Phase 2 training conditions when resuming existing Phase 3 runs.

For long-running jobs on Windows, launch training as a detached process:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/launch_background.ps1 -Script scripts/run_main.sh -Log runs/main.log -ScriptArgs "--with-secondary"
```

## Reproducibility

- A fixed training recipe is used across all main model architectures and training conditions.
- Five random seeds control weight initialization, data order, and augmentation.
- All main models are trained for 100 epochs.
- No early stopping or checkpoint selection; only the final epoch is evaluated.
- Test data are not used for gradient updates or checkpoint selection.
- Each run's `config.json` records hardware, CUDA/cuDNN, library versions, and the associated Git commit.
- Saved test logits and training predictions allow the main evaluation metrics to be recomputed without retraining.
- Experiment interruptions, methodological decisions, and deviations are documented in `LOG.md` and `DEVIATIONS.md`.

## Team Members

| Member | Contribution |
|---|---|
| Wen-Hsin Chang | Experiment 1 |
| Nicholas Smythia | Experiment 2 |
| Warren Hua | Experiment 3 |
| Yuliang Sun | Experiment 4 |

## Reference

Northcutt, C. G., Athalye, A., & Mueller, J. (2021).
Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.
NeurIPS Datasets and Benchmarks.

https://arxiv.org/abs/2103.14749