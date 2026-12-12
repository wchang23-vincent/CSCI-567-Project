# RESULTS.md

Numbers only. Interpretation is deliberately absent: the analysis and conclusions are
the students' to write (TASK.md, course rules).

Generated 2026-12-12 01:16:28 by `python -m src.analyze`.

## How to read these numbers

Every cell is `mean ± std [95% CI] (n=slice size)` where:

- **mean** and **std** are over the training seeds (std uses ddof=1).
- **95% CI** is a percentile bootstrap with 10000 resamples in which
  seeds and test examples are resampled **jointly** -- one example resample and one
  seed resample per replicate, shared across all model x condition cells, so the CIs of
  differences and of the interaction statistic are computed within replicate.
- **n** is the number of test examples in the slice. Anything with n < 100 is marked **low-n**.

Seeds used: [0, 1, 2, 3, 4]. Epochs E = 100.

### Slice definitions

| slice | n | definition |
|---|---:|---|
| whole test set | 10000 | all CIFAR-10 test examples |
| (a) correctly labeled | 9946 | not human-confirmed as a label error |
| (b) mislabeled | 54 | human-confirmed label errors (<=2 of 5 MTurk workers chose the given label) |
| (b) n=36 subset | 36 | the slice-(b) examples that have a single corrected label |
| corrected-label eligible | 9982 | 10000 minus the 18 slice-(b) examples with no single corrected label |

## 1-3. Per model x condition

### Accuracy, original labels  (n=10000)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 92.04% ± 0.13 [91.58, 92.52] (n=10000) | 92.10, 91.89, 91.91, 92.17, 92.14 |
| vgg11 | C2 relabel | 91.80% ± 0.17 [91.31, 92.29] (n=10000) | 91.80, 91.56, 91.86, 92.02, 91.75 |
| vgg11 | C3 remove_flagged | 91.78% ± 0.22 [91.29, 92.27] (n=10000) | 91.94, 92.07, 91.57, 91.70, 91.61 |
| vgg11 | C4 remove_random | 91.69% ± 0.22 [91.21, 92.19] (n=10000) | 91.57, 91.71, 92.05, 91.48, 91.66 |
| vgg19 | C1 orig | 93.39% ± 0.13 [92.96, 93.83] (n=10000) | 93.25, 93.36, 93.60, 93.39, 93.37 |
| vgg19 | C2 relabel | 92.76% ± 0.14 [92.31, 93.22] (n=10000) | 92.82, 92.81, 92.70, 92.93, 92.55 |
| vgg19 | C3 remove_flagged | 92.92% ± 0.15 [92.47, 93.38] (n=10000) | 92.82, 92.76, 93.11, 92.86, 93.06 |
| vgg19 | C4 remove_random | 93.05% ± 0.17 [92.60, 93.49] (n=10000) | 92.99, 92.93, 92.94, 93.35, 93.03 |

### Accuracy, corrected labels  (n=9982)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 92.26% ± 0.14 [91.79, 92.72] (n=9982) | 92.38, 92.14, 92.08, 92.39, 92.33 |
| vgg11 | C2 relabel | 92.01% ± 0.15 [91.53, 92.47] (n=9982) | 92.03, 91.78, 92.09, 92.19, 91.99 |
| vgg11 | C3 remove_flagged | 92.03% ± 0.19 [91.55, 92.50] (n=9982) | 92.17, 92.30, 91.88, 91.94, 91.89 |
| vgg11 | C4 remove_random | 91.91% ± 0.26 [91.41, 92.40] (n=9982) | 91.76, 91.95, 92.34, 91.68, 91.84 |
| vgg19 | C1 orig | 93.60% ± 0.15 [93.16, 94.02] (n=9982) | 93.44, 93.51, 93.83, 93.59, 93.62 |
| vgg19 | C2 relabel | 92.93% ± 0.12 [92.49, 93.37] (n=9982) | 93.02, 92.98, 92.87, 93.05, 92.75 |
| vgg19 | C3 remove_flagged | 93.11% ± 0.13 [92.67, 93.54] (n=9982) | 93.00, 92.98, 93.25, 93.08, 93.25 |
| vgg19 | C4 remove_random | 93.24% ± 0.16 [92.80, 93.67] (n=9982) | 93.10, 93.20, 93.20, 93.52, 93.19 |

### Accuracy on slice (a), correctly labeled  (n=9946)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 92.39% ± 0.14 [91.93, 92.86] (n=9946) | 92.48, 92.25, 92.23, 92.53, 92.48 |
| vgg11 | C2 relabel | 92.15% ± 0.16 [91.67, 92.63] (n=9946) | 92.16, 91.92, 92.20, 92.36, 92.10 |
| vgg11 | C3 remove_flagged | 92.14% ± 0.20 [91.65, 92.62] (n=9946) | 92.28, 92.42, 91.96, 92.06, 92.00 |
| vgg11 | C4 remove_random | 92.03% ± 0.23 [91.52, 92.52] (n=9946) | 91.91, 92.05, 92.42, 91.82, 91.98 |
| vgg19 | C1 orig | 93.73% ± 0.13 [93.30, 94.15] (n=9946) | 93.59, 93.68, 93.95, 93.73, 93.73 |
| vgg19 | C2 relabel | 93.07% ± 0.13 [92.63, 93.52] (n=9946) | 93.13, 93.12, 93.01, 93.22, 92.88 |
| vgg19 | C3 remove_flagged | 93.26% ± 0.14 [92.82, 93.69] (n=9946) | 93.14, 93.11, 93.41, 93.21, 93.39 |
| vgg19 | C4 remove_random | 93.38% ± 0.16 [92.94, 93.80] (n=9946) | 93.26, 93.30, 93.31, 93.67, 93.33 |

### slice (b): predicts ORIGINAL WRONG label  (n=54  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 27.41% ± 4.22 [17.78, 37.78] (n=54)  **low-n** | 22.22, 25.93, 33.33, 25.93, 29.63 |
| vgg11 | C2 relabel | 27.78% ± 1.85 [18.15, 38.15] (n=54)  **low-n** | 25.93, 25.93, 29.63, 29.63, 27.78 |
| vgg11 | C3 remove_flagged | 24.81% ± 4.26 [15.19, 35.19] (n=54)  **low-n** | 29.63, 27.78, 20.37, 25.93, 20.37 |
| vgg11 | C4 remove_random | 29.26% ± 3.31 [19.26, 39.63] (n=54)  **low-n** | 29.63, 29.63, 24.07, 29.63, 33.33 |
| vgg19 | C1 orig | 31.11% ± 2.75 [20.74, 42.22] (n=54)  **low-n** | 31.48, 35.19, 29.63, 31.48, 27.78 |
| vgg19 | C2 relabel | 35.19% ± 2.62 [24.07, 46.67] (n=54)  **low-n** | 35.19, 35.19, 35.19, 38.89, 31.48 |
| vgg19 | C3 remove_flagged | 31.48% ± 3.93 [21.11, 42.23] (n=54)  **low-n** | 33.33, 27.78, 37.04, 27.78, 31.48 |
| vgg19 | C4 remove_random | 32.59% ± 8.24 [20.74, 45.19] (n=54)  **low-n** | 42.59, 24.07, 24.07, 35.19, 37.04 |

### slice (b): mean softmax prob on the original wrong label  (n=54  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 26.70% ± 1.75 [18.67, 35.46] (n=54)  **low-n** | 25.75, 24.44, 29.05, 26.71, 27.53 |
| vgg11 | C2 relabel | 25.79% ± 1.78 [17.75, 34.78] (n=54)  **low-n** | 25.53, 25.51, 24.93, 28.81, 24.14 |
| vgg11 | C3 remove_flagged | 24.16% ± 3.91 [15.65, 33.59] (n=54)  **low-n** | 27.93, 27.54, 18.68, 24.75, 21.91 |
| vgg11 | C4 remove_random | 28.02% ± 2.97 [19.37, 37.49] (n=54)  **low-n** | 28.12, 28.37, 24.71, 26.30, 32.62 |
| vgg19 | C1 orig | 31.48% ± 2.00 [21.91, 41.92] (n=54)  **low-n** | 29.90, 33.48, 30.87, 33.70, 29.44 |
| vgg19 | C2 relabel | 34.54% ± 2.27 [24.23, 45.76] (n=54)  **low-n** | 33.76, 33.65, 35.11, 38.12, 32.07 |
| vgg19 | C3 remove_flagged | 30.84% ± 2.52 [21.43, 40.88] (n=54)  **low-n** | 30.46, 29.90, 34.77, 27.87, 31.22 |
| vgg19 | C4 remove_random | 33.52% ± 7.35 [22.59, 45.51] (n=54)  **low-n** | 41.86, 26.69, 25.11, 35.30, 38.63 |

### slice (b, n=36 subset): predicts original wrong label  (n=36  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 31.67% ± 4.21 [19.44, 45.00] (n=36)  **low-n** | 27.78, 27.78, 36.11, 30.56, 36.11 |
| vgg11 | C2 relabel | 28.89% ± 3.73 [16.11, 42.78] (n=36)  **low-n** | 25.00, 25.00, 30.56, 33.33, 30.56 |
| vgg11 | C3 remove_flagged | 27.22% ± 3.04 [15.00, 40.56] (n=36)  **low-n** | 27.78, 30.56, 22.22, 27.78, 27.78 |
| vgg11 | C4 remove_random | 29.44% ± 4.21 [16.67, 42.78] (n=36)  **low-n** | 30.56, 30.56, 22.22, 30.56, 33.33 |
| vgg19 | C1 orig | 31.67% ± 3.73 [17.78, 46.11] (n=36)  **low-n** | 33.33, 36.11, 27.78, 33.33, 27.78 |
| vgg19 | C2 relabel | 35.56% ± 4.12 [21.67, 50.00] (n=36)  **low-n** | 30.56, 36.11, 36.11, 41.67, 33.33 |
| vgg19 | C3 remove_flagged | 32.78% ± 4.12 [19.44, 46.67] (n=36)  **low-n** | 33.33, 30.56, 38.89, 27.78, 33.33 |
| vgg19 | C4 remove_random | 34.44% ± 7.51 [21.11, 49.44] (n=36)  **low-n** | 38.89, 25.00, 27.78, 38.89, 41.67 |

### slice (b, n=36 subset): predicts corrected label  (n=36  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 55.56% ± 6.51 [41.11, 70.00] (n=36)  **low-n** | 63.89, 61.11, 50.00, 52.78, 50.00 |
| vgg11 | C2 relabel | 55.00% ± 6.92 [40.56, 69.44] (n=36)  **low-n** | 55.56, 52.78, 61.11, 44.44, 61.11 |
| vgg11 | C3 remove_flagged | 61.67% ± 4.56 [47.22, 75.00] (n=36)  **low-n** | 61.11, 58.33, 69.44, 58.33, 61.11 |
| vgg11 | C4 remove_random | 57.78% ± 8.43 [42.78, 72.22] (n=36)  **low-n** | 50.00, 63.89, 69.44, 52.78, 52.78 |
| vgg19 | C1 orig | 56.11% ± 6.63 [42.22, 70.00] (n=36)  **low-n** | 52.78, 47.22, 61.11, 55.56, 63.89 |
| vgg19 | C2 relabel | 53.33% ± 6.02 [38.33, 68.33] (n=36)  **low-n** | 61.11, 52.78, 52.78, 44.44, 55.56 |
| vgg19 | C3 remove_flagged | 52.78% ± 3.40 [38.89, 66.67] (n=36)  **low-n** | 52.78, 55.56, 47.22, 55.56, 52.78 |
| vgg19 | C4 remove_random | 55.56% ± 6.80 [41.11, 69.44] (n=36)  **low-n** | 47.22, 63.89, 61.11, 52.78, 52.78 |

### slice (b, n=36 subset): predicts something else  (n=36  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 12.78% ± 3.17 [4.44, 22.79] (n=36)  **low-n** | 8.33, 11.11, 13.89, 16.67, 13.89 |
| vgg11 | C2 relabel | 16.11% ± 7.19 [6.11, 28.33] (n=36)  **low-n** | 19.44, 22.22, 8.33, 22.22, 8.33 |
| vgg11 | C3 remove_flagged | 11.11% ± 1.96 [3.89, 20.00] (n=36)  **low-n** | 11.11, 11.11, 8.33, 13.89, 11.11 |
| vgg11 | C4 remove_random | 12.78% ± 5.76 [5.00, 22.79] (n=36)  **low-n** | 19.44, 5.56, 8.33, 16.67, 13.89 |
| vgg19 | C1 orig | 12.22% ± 3.17 [4.44, 21.67] (n=36)  **low-n** | 13.89, 16.67, 11.11, 11.11, 8.33 |
| vgg19 | C2 relabel | 11.11% ± 1.96 [3.89, 20.00] (n=36)  **low-n** | 8.33, 11.11, 11.11, 13.89, 11.11 |
| vgg19 | C3 remove_flagged | 14.44% ± 1.24 [6.11, 24.44] (n=36)  **low-n** | 13.89, 13.89, 13.89, 16.67, 13.89 |
| vgg19 | C4 remove_random | 10.00% ± 3.17 [2.78, 19.44] (n=36)  **low-n** | 13.89, 11.11, 11.11, 8.33, 5.56 |

### slice (b, n=36): mean prob on original wrong label  (n=36  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 30.70% ± 2.35 [20.20, 42.28] (n=36)  **low-n** | 30.82, 27.40, 30.77, 30.45, 34.04 |
| vgg11 | C2 relabel | 26.84% ± 2.24 [16.31, 38.46] (n=36)  **low-n** | 26.04, 26.16, 26.28, 30.74, 24.98 |
| vgg11 | C3 remove_flagged | 26.37% ± 3.54 [15.42, 38.42] (n=36)  **low-n** | 28.63, 29.57, 20.49, 26.70, 26.45 |
| vgg11 | C4 remove_random | 29.46% ± 3.14 [18.11, 41.71] (n=36)  **low-n** | 30.29, 31.28, 24.75, 28.15, 32.85 |
| vgg19 | C1 orig | 32.82% ± 2.73 [20.41, 46.36] (n=36)  **low-n** | 32.55, 35.97, 31.45, 34.95, 29.17 |
| vgg19 | C2 relabel | 34.82% ± 3.02 [21.88, 48.47] (n=36)  **low-n** | 31.08, 33.36, 35.79, 39.23, 34.65 |
| vgg19 | C3 remove_flagged | 31.97% ± 3.68 [20.46, 44.65] (n=36)  **low-n** | 29.79, 34.09, 36.52, 27.06, 32.36 |
| vgg19 | C4 remove_random | 35.24% ± 6.70 [22.37, 48.80] (n=36)  **low-n** | 39.65, 27.03, 29.23, 38.08, 42.20 |

### slice (b, n=36): mean prob on corrected label  (n=36  **low-n**)

| model | condition | mean ± std [95% CI] | per-seed values |
|---|---|---|---|
| vgg11 | C1 orig | 53.99% ± 4.83 [41.58, 66.42] (n=36)  **low-n** | 59.26, 58.99, 51.60, 51.44, 48.66 |
| vgg11 | C2 relabel | 55.64% ± 6.64 [41.90, 68.84] (n=36)  **low-n** | 54.79, 53.39, 62.89, 46.16, 60.95 |
| vgg11 | C3 remove_flagged | 59.88% ± 3.85 [47.23, 72.42] (n=36)  **low-n** | 57.34, 57.66, 65.84, 56.88, 61.70 |
| vgg11 | C4 remove_random | 56.66% ± 5.62 [44.10, 69.82] (n=36)  **low-n** | 53.23, 58.68, 65.38, 54.96, 51.04 |
| vgg19 | C1 orig | 53.26% ± 6.03 [39.92, 66.44] (n=36)  **low-n** | 53.22, 44.60, 56.25, 51.36, 60.88 |
| vgg19 | C2 relabel | 52.76% ± 4.71 [38.51, 67.15] (n=36)  **low-n** | 59.23, 53.27, 51.30, 46.16, 53.83 |
| vgg19 | C3 remove_flagged | 52.46% ± 4.62 [39.99, 65.10] (n=36)  **low-n** | 57.04, 49.90, 47.57, 57.76, 50.06 |
| vgg19 | C4 remove_random | 53.36% ± 6.35 [39.89, 66.85] (n=36)  **low-n** | 45.42, 60.96, 58.67, 51.13, 50.64 |

## 4. The pre-registered interaction statistic

All of section 4 is the **original-wrong-label rate on slice (b)**, in percentage points.

### vgg11 (small) vs vgg19 (large)   (slice (b) n=54  **low-n**)

`Large - Small` within each condition:

| condition | Large - Small (pp) | 95% CI |
|---|---:|---|
| C1 orig | +3.70 | [-7.41, +14.44] |
| C2 relabel | +7.41 | [-1.48, +16.31] |
| C3 remove_flagged | +6.67 | [-1.85, +16.30] |
| C4 remove_random | +3.33 | [-6.30, +14.07] |

Interaction statistics:

| statistic | definition | point (pp) | 95% CI | bootstrap two-sided p vs 0 |
|---|---|---:|---|---:|
| `interaction_C1_vs_C2` | (Large - Small)_C1 orig - (Large - Small)_C2 relabel | -3.70 | [-14.81, +6.30] | 0.4930 |
| `interaction_C3_vs_C4` | (Large - Small)_C3 remove_flagged - (Large - Small)_C4 remove_random | +3.33 | [-9.63, +15.93] | 0.5950 |
| `interaction_C1_vs_C4` | (Large - Small)_C1 orig - (Large - Small)_C4 remove_random | +0.37 | [-12.96, +13.33] | 0.9612 |

`interaction_C1_vs_C2` is the pre-registered key statistic from TASK.md.

## 5. CIFAR-10H ambiguity analysis

Human entropy is computed from `cifar10h-probs.npy` in nats. Plain entropy quantiles
would be degenerate -- 4393 of the 10000 test images have zero human entropy, so every
quantile edge below the 44th percentile is 0 -- so bin 0 holds the unanimous images and
bins Q1-Q4 are quartiles of the remaining non-unanimous images.

| bin | definition (entropy, nats) | n |
|---|---|---:|
| 0 | H = 0 (unanimous) | 4393 |
| 1 | Q1: 0.086-0.097 | 777 |
| 2 | Q2: 0.097-0.184 | 2024 |
| 3 | Q3: 0.184-0.356 | 1391 |
| 4 | Q4: 0.356-1.983 | 1415 |

### Accuracy and cross-entropy against the human soft labels, per bin

Cross-entropy is `-sum_c h[i,c] log q[i,c]` with `h` the CIFAR-10H soft label and `q`
the model softmax; lower is closer to the human distribution.

| model | condition | bin | n | mean H | acc vs original | acc vs corrected | CE vs human |
|---|---|---|---:|---:|---|---|---|
| vgg11 | C1 orig | H = 0 (unanimous) | 4393 | 0.000 | 96.85% ± 0.09 | 96.89% ± 0.08 | 0.1181 ± 0.0028 |
| vgg11 | C1 orig | Q1: 0.086-0.097 | 777 | 0.094 | 93.90% ± 0.40 | 93.90% ± 0.40 | 0.4411 ± 0.0260 |
| vgg11 | C1 orig | Q2: 0.097-0.184 | 2024 | 0.113 | 93.53% ± 0.23 | 93.53% ± 0.23 | 0.4697 ± 0.0120 |
| vgg11 | C1 orig | Q3: 0.184-0.356 | 1391 | 0.242 | 89.33% ± 0.28 | 89.46% ± 0.31 | 0.9204 ± 0.0162 |
| vgg11 | C1 orig | Q4: 0.356-1.983 | 1415 | 0.641 | 76.64% ± 0.79 | 77.77% ± 0.85 | 2.2629 ± 0.0407 |
| vgg11 | C2 relabel | H = 0 (unanimous) | 4393 | 0.000 | 96.79% ± 0.24 | 96.82% ± 0.24 | 0.1183 ± 0.0072 |
| vgg11 | C2 relabel | Q1: 0.086-0.097 | 777 | 0.094 | 93.28% ± 0.36 | 93.28% ± 0.36 | 0.4619 ± 0.0114 |
| vgg11 | C2 relabel | Q2: 0.097-0.184 | 2024 | 0.113 | 93.64% ± 0.57 | 93.64% ± 0.57 | 0.4742 ± 0.0138 |
| vgg11 | C2 relabel | Q3: 0.184-0.356 | 1391 | 0.242 | 89.33% ± 0.47 | 89.43% ± 0.53 | 0.9250 ± 0.0125 |
| vgg11 | C2 relabel | Q4: 0.356-1.983 | 1415 | 0.641 | 75.27% ± 1.02 | 76.43% ± 0.96 | 2.3552 ± 0.0332 |
| vgg11 | C3 remove_flagged | H = 0 (unanimous) | 4393 | 0.000 | 96.56% ± 0.20 | 96.59% ± 0.19 | 0.1233 ± 0.0079 |
| vgg11 | C3 remove_flagged | Q1: 0.086-0.097 | 777 | 0.094 | 93.93% ± 0.63 | 93.93% ± 0.63 | 0.4639 ± 0.0202 |
| vgg11 | C3 remove_flagged | Q2: 0.097-0.184 | 2024 | 0.113 | 93.49% ± 0.47 | 93.49% ± 0.47 | 0.4806 ± 0.0116 |
| vgg11 | C3 remove_flagged | Q3: 0.184-0.356 | 1391 | 0.242 | 89.00% ± 0.44 | 89.14% ± 0.40 | 0.9362 ± 0.0123 |
| vgg11 | C3 remove_flagged | Q4: 0.356-1.983 | 1415 | 0.641 | 76.03% ± 0.57 | 77.43% ± 0.41 | 2.3155 ± 0.0396 |
| vgg11 | C4 remove_random | H = 0 (unanimous) | 4393 | 0.000 | 96.37% ± 0.32 | 96.40% ± 0.33 | 0.1294 ± 0.0095 |
| vgg11 | C4 remove_random | Q1: 0.086-0.097 | 777 | 0.094 | 93.72% ± 0.29 | 93.72% ± 0.29 | 0.4628 ± 0.0193 |
| vgg11 | C4 remove_random | Q2: 0.097-0.184 | 2024 | 0.113 | 93.73% ± 0.38 | 93.73% ± 0.38 | 0.4751 ± 0.0104 |
| vgg11 | C4 remove_random | Q3: 0.184-0.356 | 1391 | 0.242 | 88.90% ± 0.43 | 89.04% ± 0.42 | 0.9359 ± 0.0156 |
| vgg11 | C4 remove_random | Q4: 0.356-1.983 | 1415 | 0.641 | 75.90% ± 0.77 | 77.01% ± 1.02 | 2.2987 ± 0.0159 |
| vgg19 | C1 orig | H = 0 (unanimous) | 4393 | 0.000 | 97.45% ± 0.23 | 97.48% ± 0.23 | 0.1076 ± 0.0096 |
| vgg19 | C1 orig | Q1: 0.086-0.097 | 777 | 0.094 | 95.11% ± 0.60 | 95.11% ± 0.60 | 0.3750 ± 0.0304 |
| vgg19 | C1 orig | Q2: 0.097-0.184 | 2024 | 0.113 | 95.37% ± 0.34 | 95.37% ± 0.34 | 0.4088 ± 0.0134 |
| vgg19 | C1 orig | Q3: 0.184-0.356 | 1391 | 0.242 | 91.47% ± 0.60 | 91.56% ± 0.67 | 0.8457 ± 0.0329 |
| vgg19 | C1 orig | Q4: 0.356-1.983 | 1415 | 0.641 | 78.94% ± 0.58 | 80.03% ± 0.56 | 2.3001 ± 0.0401 |
| vgg19 | C2 relabel | H = 0 (unanimous) | 4393 | 0.000 | 97.12% ± 0.17 | 97.14% ± 0.17 | 0.1265 ± 0.0058 |
| vgg19 | C2 relabel | Q1: 0.086-0.097 | 777 | 0.094 | 93.82% ± 0.49 | 93.82% ± 0.49 | 0.4675 ± 0.0352 |
| vgg19 | C2 relabel | Q2: 0.097-0.184 | 2024 | 0.113 | 94.98% ± 0.16 | 94.98% ± 0.16 | 0.4415 ± 0.0202 |
| vgg19 | C2 relabel | Q3: 0.184-0.356 | 1391 | 0.242 | 90.51% ± 0.54 | 90.60% ± 0.53 | 0.9224 ± 0.0261 |
| vgg19 | C2 relabel | Q4: 0.356-1.983 | 1415 | 0.641 | 77.68% ± 0.61 | 78.57% ± 0.70 | 2.3703 ± 0.0286 |
| vgg19 | C3 remove_flagged | H = 0 (unanimous) | 4393 | 0.000 | 97.27% ± 0.09 | 97.30% ± 0.08 | 0.1174 ± 0.0049 |
| vgg19 | C3 remove_flagged | Q1: 0.086-0.097 | 777 | 0.094 | 94.54% ± 0.55 | 94.54% ± 0.55 | 0.4204 ± 0.0221 |
| vgg19 | C3 remove_flagged | Q2: 0.097-0.184 | 2024 | 0.113 | 94.72% ± 0.26 | 94.72% ± 0.26 | 0.4418 ± 0.0097 |
| vgg19 | C3 remove_flagged | Q3: 0.184-0.356 | 1391 | 0.242 | 90.58% ± 0.43 | 90.68% ± 0.42 | 0.8965 ± 0.0235 |
| vgg19 | C3 remove_flagged | Q4: 0.356-1.983 | 1415 | 0.641 | 78.25% ± 0.43 | 79.24% ± 0.37 | 2.2757 ± 0.0114 |
| vgg19 | C4 remove_random | H = 0 (unanimous) | 4393 | 0.000 | 97.15% ± 0.23 | 97.19% ± 0.24 | 0.1189 ± 0.0041 |
| vgg19 | C4 remove_random | Q1: 0.086-0.097 | 777 | 0.094 | 95.37% ± 0.53 | 95.37% ± 0.53 | 0.3825 ± 0.0227 |
| vgg19 | C4 remove_random | Q2: 0.097-0.184 | 2024 | 0.113 | 95.02% ± 0.41 | 95.02% ± 0.41 | 0.4357 ± 0.0114 |
| vgg19 | C4 remove_random | Q3: 0.184-0.356 | 1391 | 0.242 | 90.93% ± 0.62 | 91.00% ± 0.59 | 0.8715 ± 0.0247 |
| vgg19 | C4 remove_random | Q4: 0.356-1.983 | 1415 | 0.641 | 78.30% ± 0.78 | 79.30% ± 0.84 | 2.2687 ± 0.0215 |

### Slice (b): original-wrong-label rate vs human mass on that wrong label

For each slice-(b) example, `x` = CIFAR-10H probability mass on the original (wrong)
label and `y` = the fraction of seeds whose argmax is that original wrong label.

All correlations below have n=54  **low-n**.

| model | condition | n | Pearson r | p | Spearman rho | p |
|---|---|---:|---:|---:|---:|---:|
| vgg11 | C1 orig | 54 | +0.2094 | 0.1286 | +0.2006 | 0.1457 |
| vgg11 | C2 relabel | 54 | +0.1561 | 0.2595 | +0.1513 | 0.2747 |
| vgg11 | C3 remove_flagged | 54 | +0.2471 | 0.0716 | +0.1901 | 0.1686 |
| vgg11 | C4 remove_random | 54 | +0.2914 | 0.0325 | +0.2445 | 0.0748 |
| vgg19 | C1 orig | 54 | +0.3882 | 0.0037 | +0.3863 | 0.0039 |
| vgg19 | C2 relabel | 54 | +0.3771 | 0.0049 | +0.3894 | 0.0036 |
| vgg19 | C3 remove_flagged | 54 | +0.3294 | 0.0150 | +0.3417 | 0.0114 |
| vgg19 | C4 remove_random | 54 | +0.3523 | 0.0090 | +0.3580 | 0.0079 |

## 6. Figures

- `figures/main_wronglabel_rate.png` -- original-wrong-label rate on slice (b), x = condition, bars small vs large, error bars 95% bootstrap CI.
- `figures/acc_by_ambiguity.png` -- accuracy by CIFAR-10H ambiguity bin, one panel per condition.
- `figures/phase1_prevalence.png` -- Phase 1 accuracy vs label-error prevalence.

Machine-readable copy of everything above: `artifacts/phase4_results.json`.
