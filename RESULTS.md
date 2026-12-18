# Experimental Results

## Overview

This document summarizes the results of four experiments investigating whether larger neural networks reproduce systematic annotation errors more frequently than smaller models.

The primary experiments use CIFAR-10, four neural network architectures, four training conditions, and five random seeds.

**Main finding:** Training label interventions did not consistently reduce the gap between larger and smaller models in predicting original incorrect test labels. The main interaction estimates were statistically inconclusive.

## Experiment 1 — Training Label Interventions

### Experimental Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 |
| Architectures | VGG-11/19-BN, ResNet-18/50 |
| Training Conditions | C1, C2, C3, C4 |
| Seeds per Model-Condition | 5 |
| Total Runs | 80 |
| Training Epochs | 100 |
| Batch Size | 512 |
| GPU | NVIDIA RTX 3090 |
| Bootstrap Resamples | 10,000 |

Five-fold cross-validation using ResNet-18 produced out-of-sample predictions for the training set.

Cleanlab flagged **1,322 of 50,000 training examples (2.64%)**.

The primary evaluation uses 54 test images selected under a reconstructed MTurk consensus rule.

Among these 54 images:

- 36 have an identifiable single corrected label under our rule.
- 18 have no single corrected label: 9 neither-class cases, 4 multi-label cases, and 5 ties.

The original-wrong-label rate is evaluated on all 54 images.

### Original-Wrong-Label Rate

Percentage of predictions matching the original incorrect label, averaged across five seeds.

| Model | C1 Original | C2 Relabel | C3 Remove Flagged | C4 Remove Random |
|---|---:|---:|---:|---:|
| VGG-11 | 27.4% | 27.8% | 24.8% | 29.3% |
| VGG-19 | 31.1% | 35.2% | 31.5% | 32.6% |
| ResNet-18 | 37.8% | 35.9% | 37.0% | 37.0% |
| ResNet-50 | 38.9% | 36.7% | 34.8% | 42.2% |

**Evaluation subset: n = 54 (low sample size).**

Under C1, both larger models predicted the original incorrect labels more frequently than their smaller counterparts.

However, relabeling did not consistently reduce this gap.

### Main Interaction Statistics

We define:

\[
I_{12}=(Large-Small)_{C1}-(Large-Small)_{C2}
\]

and:

\[
I_{34}=(Large-Small)_{C3}-(Large-Small)_{C4}
\]

All values below are percentage points (pp).

| Statistic | VGG-19 − VGG-11 | ResNet-50 − ResNet-18 |
|---|---|---|
| Gap C1 | +3.70 [−7.4, 14.4] | +1.11 [−9.6, 11.9] |
| Gap C2 | +7.41 [−1.5, 16.3] | +0.74 [−7.0, 8.9] |
| Gap C3 | +6.67 [−1.9, 16.3] | −2.22 [−11.5, 6.3] |
| Gap C4 | +3.33 [−6.3, 14.1] | +5.19 [−5.9, 15.6] |
| **Interaction C1–C2** | **−3.70 [−14.8, 6.3]** | **+0.37 [−11.1, 11.5]** |
| Interaction C3–C4 | +3.33 [−9.6, 15.9] | −7.41 [−18.5, 4.4] |

Values are point estimates followed by 95% joint bootstrap confidence intervals.

### Interaction Test Results

| Comparison | VGG Pair p-value | ResNet Pair p-value |
|---|---:|---:|
| C1 vs. C2 | 0.49 | 0.96 |
| C3 vs. C4 | 0.60 | 0.21 |

All main interaction confidence intervals include zero.

Therefore, the experiments do not establish a statistically reliable effect of training-label intervention on the capacity-related gap in original-wrong-label predictions.

### Overall Test Accuracy

Accuracy on all 10,000 CIFAR-10 test images using original labels.

| Model | C1 | C2 | C3 | C4 |
|---|---:|---:|---:|---:|
| VGG-11 | 92.04% | 91.80% | 91.78% | 91.69% |
| VGG-19 | 93.39% | 92.76% | 92.92% | 93.05% |
| ResNet-18 | 94.85% | 93.73% | 94.08% | 94.47% |
| ResNet-50 | 95.00% | 93.93% | 93.92% | 94.50% |

All architectures achieved high test accuracy under the original training condition.

Relabeling decreased overall test accuracy for all four models in the five-seed averages.

Removing Cleanlab-flagged examples reduced overall accuracy more than random removal for three of the four architectures.

These observations suggest that automatically identified label issues should not be treated as confirmed annotation mistakes without further verification.

### Experiment 1 Figures

- [VGG Original-Wrong-Label Rate](figures/main_wronglabel_rate.png)
- [ResNet Original-Wrong-Label Rate](figures/main_wronglabel_rate_resnet.png)
- [Label-Error Prevalence Analysis](figures/phase1_prevalence.png)

The complete machine-readable results, including per-seed metrics, are available in `artifacts/phase4_results.json`.

## Experiment 2 — Human Annotation Ambiguity

We analyzed 54 test images using CIFAR-10H human annotation distributions.

Predictions from 40 VGG runs in Experiment 1 were reused.

Two grouping strategies were evaluated:

- Pre-specified median split: 27 images per group, with median original-label support of 66.3%.
- Exploratory 50% support threshold: 37 images in the higher-support group and 17 in the lower-support group.

### Results Using the 50% Threshold

| Group | Condition | VGG-11 | VGG-19 | Large − Small Gap |
|---|---|---:|---:|---:|
| Higher support (n=37) | C1 | 30.8% | 38.9% | +8.1 pp |
| Higher support (n=37) | C2 | 29.2% | 42.7% | +13.5 pp |
| Lower support (n=17) | C1 | 20.0% | 14.1% | −5.9 pp |
| Lower support (n=17) | C2 | 24.7% | 18.8% | −5.9 pp |

In the higher-support group, the VGG gap increased from +8.1 pp to +13.5 pp after relabeling.

In the lower-support group, the gap remained at −5.9 pp.

These differences are consistent with model behavior depending on human annotation support.

However, the evaluation groups are small, the threshold analysis was exploratory, and the corresponding interaction confidence intervals include zero.

The results therefore do not establish a statistically reliable ambiguity-dependent intervention effect.

### Experiment 2 Figures

- [VGG Accuracy by Ambiguity](figures/acc_by_ambiguity.png)
- [ResNet Accuracy by Ambiguity](figures/acc_by_ambiguity_resnet.png)

## Experiment 3 — Independent VGG Replication

We investigated the VGG-11 versus VGG-19 ranking reversal in Figure 3c of Northcutt et al. (2021).

The evaluation uses the original paper's subset of 18 test images with agreed replacement labels.

We compared:

1. The published results from Northcutt et al.
2. Public pretrained VGG checkpoints.
3. Five independently trained C1 seed pairs from Experiment 1.

### Comparison on the 18-Image Subset

| Source | VGG-11 Original | VGG-19 Original | VGG-11 Corrected | VGG-19 Corrected |
|---|---:|---:|---:|---:|
| Northcutt et al. | 27.8% | 50.0% | 66.7% | 38.9% |
| Public Checkpoints | 27.8% | 33.3% | 55.6% | 55.6% |
| Experiment 1 C1 (Mean ± SD) | 33.3 ± 7.9% | 34.4 ± 6.1% | 51.1 ± 4.6% | 56.7 ± 6.1% |

### Findings

- The original paper reports a ranking reversal favoring VGG-11 after label correction.
- Both public pretrained models correctly classified 10 of the 18 images using corrected labels.
- Across five C1 seed pairs, VGG-19 performed better on corrected labels three times, VGG-11 performed better once, and the models tied once.
- None of our five C1 seed pairs reproduced the paper's ranking reversal.

The public checkpoints were not verified to be identical to the original paper's weights, and the public and team models use different classifier configurations.

The 18-image subset is also highly sensitive to individual predictions: a single image changes accuracy by approximately 5.56 percentage points.

These factors limit the strength of conclusions drawn from the replication.

Code and supporting results are available in [exp3/](exp3/).

## Experiment 4 — Reproducibility and Human Verification

### Cross-Hardware Reproducibility

We compared the original RTX 3090 training results with RTX 3070 reproduction runs.

Both VGG architectures were evaluated under C1 using three seeds.

| Model | Original RTX 3090 | Reproduction RTX 3070 |
|---|---:|---:|
| VGG-11 | 92.0% | 91.9% |
| VGG-19 | 93.4% | 93.5% |

Values are average test accuracies across three seeds, rounded to one decimal percentage point.

Both architectures differed by approximately 0.1 percentage points between the two hardware configurations.

This supports the reproducibility of overall accuracy under these experimental settings.

### Human Verification of Cleanlab-Flagged Images

We manually inspected 100 training images flagged by Cleanlab.

| Category | Count | Percentage |
|---|---:|---:|
| Appeared correctly labeled | 68 | 68% |
| Ambiguous category boundary | 29 | 29% |
| Heavy occlusion | 3 | 3% |
| **Total** | **100** | **100%** |

Most inspected images appeared correctly labeled despite being flagged by Cleanlab.

Many remaining examples involved ambiguous visual categories, especially visually similar animal classes.

These observations highlight the limitations of treating automatic label-error detection as definitive evidence of incorrect labels.

The inspection involved a single reviewer and 100 examples, so the findings should not be interpreted as a definitive estimate of Cleanlab's false-positive rate across the dataset.

The manual review records are available in `artifacts/exp4/manual_notes.txt`.

## Discussion

Across the experiments, we found limited support for the claim that larger models systematically reproduce incorrect annotations because of their increased capacity.

The primary training-label interventions did not consistently reduce the gap between larger and smaller models.

The ambiguity analysis suggested that the relationship between model predictions and original labels depends on human annotation support, although the statistical evidence remains inconclusive.

Independent VGG comparisons did not reproduce the ranking reversal observed in the original paper.

Manual verification further showed that many examples automatically flagged by Cleanlab appeared correctly labeled.

Together, these findings are consistent with image ambiguity and imperfect label-error detection as possible alternative explanations, without establishing that these factors are more important than training-pipeline differences.

## Limitations

The main limitations of this study include:

- Only two architecture families and one benchmark dataset were examined.
- The primary incorrect-label evaluation subset contains only 54 images.
- The corrected-label replication subset contains only 18 images.
- Public pretrained checkpoints may differ from those used in the original paper.
- Manual verification was conducted by a single reviewer.
- Cross-hardware reproduction does not independently isolate every possible training-pipeline difference.
- Small evaluation subsets limit statistical power.

Future work could use larger datasets, independently verified labels, additional architectures, and controlled changes to training pipelines.

## Reproducibility and Data

The repository contains saved test predictions and supporting analysis outputs.

Key files include:

| File | Description |
|---|---|
| `artifacts/phase4_results.json` | Full model-condition statistics, confidence intervals, and contrasts |
| `artifacts/test_label_errors_summary.json` | Evaluation subset definitions |
| `artifacts/flagged_idx.npy` | Cleanlab-flagged training indices |
| `artifacts/train_pred_probs.npy` | Out-of-sample training probabilities |
| `runs/` | Saved training predictions and configurations |
| `figures/` | Experimental visualizations |
| `exp3/results/` | Independent VGG replication outputs |

To regenerate the complete numerical analysis from saved model predictions:

```bash
.venv/Scripts/python.exe -m src.analyze
```

**Important:** This command regenerates `RESULTS.md` and associated analysis outputs. The machine-readable JSON files remain the source of record for the full numerical details.

For setup and full reproduction instructions, see [README.md](README.md).

---

**CSCI 567 Final Project — Team 3**

University of Southern California, 2026.