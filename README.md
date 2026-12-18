# CSCI 567 Final Project — Team 3

**Do Larger Models Learn Systematic Label Errors?**

This project investigates the relationship between model capacity, annotation errors, and benchmark reliability, building on Northcutt, Athalye, and Mueller (2021), *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks*.

The original paper suggests that larger models may learn systematic annotation errors and reproduce them on test data. We investigate alternative explanations, including image ambiguity, imperfect label-error detection, and differences in training pipelines.

We conduct four experiments using CIFAR-10, Cleanlab, CIFAR-10H human annotations, and VGG/ResNet architectures.

## Key Findings

- **Training label interventions:** Relabeling or removing Cleanlab-flagged training examples did not consistently reduce the larger-versus-smaller model gap in predicting original incorrect test labels.
- **Statistical uncertainty:** The primary interaction estimates were −3.70 percentage points for VGG and +0.37 percentage points for ResNet. Both 95% confidence intervals included zero.
- **Human annotation ambiguity:** Model predictions varied with human support for the original labels, suggesting ambiguity is an important factor to investigate.
- **Independent replication:** Neither public pretrained checkpoints nor our five independently trained C1 seed pairs reproduced the VGG ranking reversal reported in the original paper.
- **Manual verification:** Of 100 Cleanlab-flagged training images, 68 appeared correctly labeled, 29 were ambiguous, and 3 were heavily occluded.

**Overall conclusion:** Our experiments do not provide clear evidence that larger models systematically reproduce annotation errors because of their greater capacity. Image ambiguity and imperfect error detection remain plausible alternative explanations.

Detailed results and confidence intervals are available in [RESULTS.md](RESULTS.md).

## Experiments

### Experiment 1 — Training Label Interventions

We trained four architectures on CIFAR-10:

- VGG-11 with Batch Normalization
- VGG-19 with Batch Normalization
- ResNet-18
- ResNet-50

Each architecture was trained under four conditions using five random seeds, producing **80 training runs**.

| Condition | Training Data | Images |
|---|---|---:|
| C1 — Original | Original CIFAR-10 training labels | 50,000 |
| C2 — Relabel | Replace 1,322 Cleanlab-flagged labels with suggested labels | 50,000 |
| C3 — Remove Flagged | Remove 1,322 flagged examples | 48,678 |
| C4 — Remove Random | Remove 1,322 randomly selected non-flagged examples | 48,678 |

Cleanlab identified 1,322 potentially problematic training examples (2.64%) using out-of-sample probabilities from five-fold stratified ResNet-18 cross-validation.

The primary evaluation subset contains 54 CIFAR-10 test images identified using a reconstructed human-annotation consensus rule: at most two of five MTurk annotators selected the original label.

Our primary metric is the **original-wrong-label rate**, measuring how frequently a model predicts the original incorrect label on these 54 images.

The pre-specified interaction statistic is:

\[
I = (Large-Small)_{C1} - (Large-Small)_{C2}
\]

We also evaluate the corresponding C3–C4 contrast.

Confidence intervals are estimated using 10,000 joint bootstrap resamples of test examples and random seeds.

### Experiment 2 — Human Annotation Ambiguity

We investigate whether predictions on the 54-image evaluation subset depend on human annotation ambiguity.

Using CIFAR-10H human label distributions, we compare VGG-11 and VGG-19 across all four training conditions.

We evaluate groups defined by a pre-specified median split and an exploratory 50% human-support threshold.

The analysis reuses the 40 VGG training runs from Experiment 1.

### Experiment 3 — Independent VGG Replication

We examine the VGG-11 and VGG-19 ranking reversal reported in Figure 3c of Northcutt et al. (2021).

The comparison uses the original paper's 18-image corrected-label subset.

We evaluate:

- Public pretrained VGG checkpoints from [Huy Phan's PyTorch CIFAR-10 repository](https://github.com/huyvnphan/PyTorch_CIFAR10).
- Five pairs of independently trained C1 models from Experiment 1.

Neither comparison reproduces the reported ranking reversal.

Implementation, saved predictions, and reproduction instructions are available in [exp3/](exp3/).

### Experiment 4 — Reproducibility and Human Verification

We examine the reliability of the experimental findings through:

**Cross-hardware reproducibility**

- Reproduce VGG-11 and VGG-19 C1 training on an RTX 3070 using three seeds.
- Compare results against the original RTX 3090 experiments.
- Evaluate additional VGG-11 runs under the remaining training conditions.

**Human verification**

- Manually examine 100 Cleanlab-flagged training images.
- Categorize examples as correctly labeled, ambiguous, or heavily occluded.
- Assess whether automatically flagged examples necessarily represent genuine annotation errors.

## Repository Structure

| Path | Description |
|---|---|
| `README.md` | Project overview, methodology, and reproduction instructions |
| `RESULTS.md` | Experimental findings, statistical analysis, and limitations |
| `src/` | Data processing, model definitions, training, and evaluation |
| `scripts/` | Experiment execution and reproduction scripts |
| `configs/` | Fixed training configuration |
| `artifacts/` | Processed datasets, label-error indices, and analysis outputs |
| `runs/` | Saved model predictions, configurations, and training records |
| `figures/` | Experimental visualizations |
| `exp3/` | Independent VGG replication and supporting results |
| `requirements.txt` | Python dependencies |

## Environment

The primary experiments were performed using:

| Component | Configuration |
|---|---|
| GPU | NVIDIA RTX 3090 (24 GB) |
| OS | Windows 11 |
| Python | 3.14.7 |
| PyTorch | 2.11.0+cu128 |
| CUDA Runtime | 12.8 |
| Training Epochs | 100 |
| Batch Size | 512 |
| Random Seeds | 0, 1, 2, 3, 4 |
| Training Precision | BF16 automatic mixed precision |

All main experiments use a fixed training recipe without early stopping or test-based checkpoint selection.

## Setup

The following commands assume Windows with Git Bash and Python 3.14.

```bash
git clone https://github.com/wchang23-vincent/CSCI-567-Project.git
cd CSCI-567-Project

py -3.14 -m venv .venv

.venv/Scripts/python.exe -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128

.venv/Scripts/python.exe -m pip install -r requirements.txt

git clone https://github.com/cleanlab/label-errors.git external/label-errors
git clone https://github.com/jcpeterson/cifar-10h.git external/cifar-10h
```

CIFAR-10 is downloaded automatically during Phase 0.

### Reproduce Results Without Retraining

The repository includes saved model predictions and processed experimental artifacts.

After completing environment setup, regenerate the statistical analysis and figures using:

```bash
.venv/Scripts/python.exe -m src.analyze
```

**Note:** This command regenerates `RESULTS.md` and the associated analysis outputs from saved predictions.

### Full Training Pipeline

Run the following commands from the repository root in Git Bash:

```bash
# Phase 0: Data preparation and environment checks
scripts/run_phase0.sh

# Phase 1: Initial sanity experiments
scripts/run_phase1.sh

# Phase 1: Label-error prevalence analysis
.venv/Scripts/python.exe -m src.evaluate --phase1

# Phase 2: Cleanlab detection and training conditions
scripts/run_phase2.sh

# Phase 3: Train all 80 model-condition-seed combinations
scripts/run_main.sh --with-secondary

# Phase 4: Statistical analysis
.venv/Scripts/python.exe -m src.analyze
```

Completed training runs containing `done.flag` are skipped automatically.

For fresh reproduction, use a separate working copy. When resuming existing experiments, preserve the training-condition artifacts and avoid rerunning Phase 2.

## Reproducibility

- A fixed training configuration is used across the four architectures and four conditions.
- Five random seeds control initialization, data ordering, and augmentation.
- Models are trained for 100 epochs and evaluated using final checkpoints only.
- Test examples are not used for gradient updates or checkpoint selection.
- Each run records its environment and configuration.
- Saved predictions enable statistical analysis without retraining.
- Low-sample-size evaluation subsets are explicitly identified.
- Machine-readable numerical results are stored in `artifacts/phase4_results.json`.

## Team Contributions

| Team Member | Contribution |
|---|---|
| Wen-Hsin Chang | Experiment 1 — Training Label Interventions |
| Nicholas Smythia | Experiment 2 — Human Annotation Ambiguity |
| Warren Hua | Experiment 3 — Independent VGG Replication |
| Yuliang Sun | Experiment 4 — Reproducibility and Human Verification |

All team members contributed to the final report.

## References

Northcutt, C. G., Athalye, A., & Mueller, J. (2021). *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks.* NeurIPS Datasets and Benchmarks.

[Paper](https://arxiv.org/abs/2103.14749)

Peterson, J. C., Battleday, R. M., Griffiths, T. L., & Russakovsky, O. (2019). *Human Uncertainty Makes Classification More Robust.* ICCV.