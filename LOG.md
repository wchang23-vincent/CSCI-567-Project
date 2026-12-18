# LOG.md — append-only, timestamped

Timestamps are local machine time, format `YYYY-MM-DD HH:MM`.

---

## 2026-11-20 02:15 — Phase 0 start: environment detection

**OS route decision.** Platform is native Windows 11 Home (10.0.26300); shells available are
PowerShell and MSYS2/Git-Bash (`MINGW64_NT-10.0-26300`). Per TASK.md I first checked for WSL2:

```
$ wsl.exe --status
Windows Subsystem for Linux has not been installed. Run 'wsl.exe --install' to install.
$ wsl.exe --list --verbose
(same message)
```

WSL2 is **not installed** on this machine. I did not install it — that requires a reboot and an
admin decision that is not mine to make. **Route taken: native Windows.** Consequences, all
handled in the code:

- No `nohup`. Long jobs are launched as a detached background process with PowerShell
  `Start-Process -WindowStyle Hidden`, stdout/stderr redirected to a log file.
- All Python entry points are guarded with `if __name__ == "__main__":`.
- DataLoader worker count is 0 everywhere (the input pipeline is GPU-resident anyway, see
  Phase 0 item 6), which also sidesteps Windows process-spawn overhead.

**Hardware.**

```
$ nvidia-smi
NVIDIA-SMI 610.88   KMD Version: 610.88   CUDA UMD Version: 13.3
GPU 0: NVIDIA GeForce RTX 3090, WDDM driver model, 24576 MiB total
```

Note: this GPU is also driving the desktop (WDDM) and had ~1.4 GiB in use by
Windows/Chrome/VS Code at the time of the check. Usable VRAM for training is therefore
~23 GiB rather than the nominal 24 GiB. Compute capability 8.6;
`torch.cuda.is_bf16_supported()` is True.

**Disk.** `C:` 1.9 T total, 212 G available. Enough: the 40 primary runs store logits only
(10000x10 float32 = 400 KB per run) and no checkpoints.

**Python.** No conda. Two interpreters present: 3.14.7 (`pythoncore-3.14-64`) and 3.11
(Microsoft Store build). Chose **3.14.7**, because the Store build of 3.11 uses redirected
AppData paths that make venvs flaky, and because CUDA wheels exist for cp314:
`pip index versions torch --index-url .../cu128` returns 2.11.0+cu128, 2.10.0, 2.9.1, 2.9.0.

**Env created** at `.venv` (3.14.7). Installed torch 2.11.0+cu128 / torchvision 0.26.0+cu128
from the PyTorch cu128 index, then pandas scipy matplotlib scikit-learn cleanlab pyyaml tqdm
from PyPI. Versions pinned in `requirements.txt` via `pip freeze`. Key versions:
torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.4, cleanlab 2.9.0,
scikit-learn 1.9.1, scipy 1.18.1, pandas 3.1.1, matplotlib 3.11.2.

CUDA verified from inside the venv:

```
torch 2.11.0+cu128 | cuda avail True | cuda ver 12.8
gpu NVIDIA GeForce RTX 3090 | bf16 supported True | capability (8, 6)
```

The driver reports CUDA 13.3 and the wheels are built against 12.8; that is the normal
backward-compatible configuration and it works.

**Network.** Both required network operations work from this machine:

- `git ls-remote https://github.com/cleanlab/label-errors` returns refs, so cloning works.
- CIFAR-10 downloads via torchvision from `www.cs.toronto.edu` (slow, ~170 MB; see below).

No manual downloads are needed from the humans.

---

## 2026-11-20 02:20 — Phase 0 item 4: label-errors repo, CIFAR-10 test-set errors

Cloned `https://github.com/cleanlab/label-errors` into `external/label-errors`
(main @ `6d5d6b31a13216290afc40e5c6319399c4d15c06`).

**Files I used** (exact paths, all under `external/label-errors/`):

| File | What it is | Verified shape/dtype |
|---|---|---|
| `original_test_labels/cifar10_test_set_original_labels.npy` | original CIFAR-10 test labels, in test-set order | (10000,) uint16, values 0..9 |
| `cross_validated_predicted_probabilities/cifar10_test_set_pyx.npy` | cleanlab out-of-sample predicted probabilities for the test set | (10000,10) float64, rows sum to 1 |
| `cross_validated_predicted_labels/cifar10_test_set_pyx_argmax_predicted_labels.npy` | argmax of the above | (10000,) uint16 |
| `mturk/cifar10_mturk.json` | the human (MTurk) validation results | 275 records |

Note: the repo README's two bullets describing `cross_validated_predicted_labels` and
`cross_validated_predicted_probabilities` have their type descriptions **swapped**. The actual
contents are as in the table above. I verified this rather than trusting the README:
`pyx.argmax(1) == predicted_labels` holds for all 10000 rows.

**Cross-checks that MTurk `id` is the global CIFAR-10 test index** (all passed):

- 275 MTurk records; `id` unique, range 20..9982.
- `original_test_labels[id] == given_original_label` for all 275 records.
- `pyx.argmax(1)[id] == our_guessed_label` for all 275 records.

This confirms the README's claim that all four files share one index, and that `id` indexes
directly into the 10000-example CIFAR-10 test set. I separately confirm below (after the
CIFAR-10 download) that this ordering matches torchvision's test-set order.

**MTurk schema** (from `mturk/README.md`, confirmed against the data): each flagged example was
shown to exactly 5 workers, who each chose one of `given` / `guessed` / `neither` / `both`
("both" = the image contains both the given and the guessed class). Vote rows sum to 5 for all
275 records.

**How I derived "is a label error" — and why.** The repo ships no boolean error flag, so the
rule has to be reconstructed. I did not guess: I enumerated candidate consensus rules and
compared each resulting count against the paper's reported CIFAR-10 figure (54).

```
total cleanlab-flagged CIFAR-10 test examples sent to MTurk     : 275
RULE A  guessed > given                                         :  27
RULE B  guessed >= 3 (strict majority voted the guessed label)  :  18
RULE C  given <= 2 (a majority agreed the given label is wrong)  :  54   <-- matches paper
RULE D  guessed is the plurality, no tie                        :  21
RULE E  guessed > given and guessed >= neither and >= both      :  25
RULE F  guessed is the strict plurality                         :  21
```

**RULE C reproduces the paper's count exactly (54 of 10000 = 0.54%)**, which is the figure
Northcutt et al. report for the CIFAR-10 test set. I therefore adopt RULE C as the operational
definition of "Northcutt et al. found this example mislabeled":

> an example is a label error iff **at most 2 of the 5 workers chose the given label**,
> i.e. a majority of workers agreed the original label is not correct.

So: **275 examples were flagged by cleanlab; 54 of those were human-confirmed label errors; the
other 221 were not confirmed** (a majority of workers stood by the original label).

**How I derived the corrected label for each of the 54.** Within an error I look only at the
three non-`given` options and take the strict argmax of {`guessed`, `neither`, `both`}:

| Outcome | n | Corrected label |
|---|---|---|
| `guessed` is the strict max | **36** | `our_guessed_label` (= `pyx.argmax`) — a single corrected label exists |
| `neither` is the strict max | 9 | none — workers said the image is neither class |
| `both` is the strict max (multi-label) | 4 | none — ambiguous / multi-label |
| tie among the three | 5 | none — no single winner |
| **total** | **54** | **36** usable corrected labels |

So **36 of the 54 have a single corrected label; 18 do not** (9 "neither", 4 multi-label,
5 ties). The 18 are the "ambiguous/multi-label" group TASK.md asks to be noted separately. They
stay in slice (b) for the original-wrong-label statistic, which needs no corrected label, and
are excluded from any corrected-label accuracy, which is therefore reported with n=36.

The 5 tie cases, for the record (votes as given/guessed/neither/both):

```
id=1300  2/1/2/0     id=2010  2/1/0/2     id=3113  1/2/2/0
id=3600  1/2/0/2     id=3753  2/0/2/1
```

The other 13 unusable ones have a strict `neither` or `both` winner.

**Slice definitions used from here on**, over the 10000 CIFAR-10 test examples:

- slice (b) "mislabeled" = the **54** RULE-C label errors.
- slice (a) "correctly labeled" = the **9946** examples not in slice (b). Note this includes
  the 221 cleanlab-flagged-but-human-rejected examples: by the human verdict they are correctly
  labeled, so they belong in (a). I save their indices separately as
  `artifacts/test_flagged_not_error_idx.npy` in case the humans want a third slice.

---

## 2026-11-20 02:24 — Phase 0 item 5: CIFAR-10H

Cloned `https://github.com/jcpeterson/cifar-10h` into `external/cifar-10h`.
Used `data/cifar10h-probs.npy` and `data/cifar10h-counts.npy`.

- `cifar10h-probs.npy`: **shape (10000, 10)**, float64; every row sums to 1.0 (max deviation
  2e-16). Shape verified as TASK.md requires.
- `cifar10h-counts.npy`: (10000, 10) int64. Votes per image: min 47, max 63, mean 51.1.
- The repo README states the row order matches the original CIFAR-10 test-set order.
- **Agreement rate: `argmax(cifar10h-probs)` equals the original CIFAR-10 test label for
  99.21% of the 10000 images (9921/10000).** This is the "vast majority" check TASK.md asks
  for, and it independently corroborates the row alignment.


---

## 2026-11-20 02:30 — Phase 0 item 6, part 1: pipeline implemented and unit-checked

Wrote the full pipeline (see `README.md` for the module map). The timing run itself is blocked
on the CIFAR-10 download, so I verified every component that can be checked without the
dataset.

**Models.** All four build and run a bf16 `channels_last` forward pass on the 3090:

| model | params |
|---|---|
| VGG-11 (BN) | 9.23 M |
| VGG-19 (BN) | 20.04 M |
| ResNet-18 | 11.17 M |
| ResNet-50 | 23.52 M |

**GPU input pipeline** (`src/data.py:GpuCifar`), checked on synthetic uint8 arrays:

- Training images are pre-padded once to 40x40 (zero padding is deterministic), so each batch
  costs a single gather. Per-sample crop offsets and horizontal flips are folded into the
  row/column index arithmetic, with the flip done by reversing the column indices.
- Data is kept NHWC, so the closing `permute(0, 3, 1, 2)` produces an NCHW tensor whose strides
  already *are* `torch.channels_last` — no copy needed. Verified:
  `xb.is_contiguous(memory_format=torch.channels_last)` is True for both the train and the
  eval path.
- Centre crop of the padded tensor equals the original image (so padding/indexing is aligned).
- Two draws from the same generator differ (augmentation is actually random), and
  un-normalizing lands back in 0.0–255.0.
- **Throughput 1.32 M images/s**, i.e. ~38 ms of augmentation per 50 k epoch. The CPU cannot be
  the bottleneck, which was the point of putting the pipeline on the GPU.

**LR schedule** (`lr_at`): at E=60, batch 512 -> 98 steps/epoch, 5880 total steps, warmup 294
steps (5.0%, = 3.0 epochs). Reaches exactly peak 0.2 at the end of warmup, is monotone
decreasing afterwards, and ends at 1.6e-8. Checked explicitly.

**Joint bootstrap** (`src/analyze.py:bootstrap_cells`): the bootstrap mean matches the point
estimate to within 3e-4 on synthetic data, and 10 000 resamples over a 10 000-example slice for
two cells take 1.2 s. Implementation note: the example resample is expressed as multinomial
counts, so the inner reduction over examples is a matmul; one example resample and one seed
resample are drawn per replicate and shared across every model x condition cell, which is what
makes the CI of a difference or interaction correct rather than the CI of two independent
quantities glued together.

**Environment record**: `config.json` captures GPU name, driver 610.88, CUDA 12.8, cuDNN
9.19.0, torch/torchvision/numpy versions, platform, hostname and the git commit.

### Bug found and fixed: cp950 default encoding

This machine's locale is **cp950** (Traditional Chinese), so Python's default text encoding is
not UTF-8. `load_config()` crashed with
`UnicodeDecodeError: 'cp950' codec can't decode byte 0xe2 in position 18` on the em-dash in
`configs/default.yaml`.

Fix: every text `open()` in `src/` now passes `encoding="utf-8"` explicitly, and the three
phase scripts export `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1` so that redirected logs
cannot die on a non-ASCII character either. This mattered to catch now rather than six hours
into Phase 3 with output going to a log file.

### Figure styling

Figure colors come from a colorblind-safety-validated categorical palette, taken in fixed slot
order. Validated with the palette checker rather than eyeballed:

```
2 series (bars):  #2a78d6,#eb6834                  -> all checks PASS
4 series (lines): #2a78d6,#eb6834,#1baf7a,#eda100  -> all PASS, contrast WARN on slots 3-4
```

The contrast warning on the aqua/yellow slots obliges "relief": the line figure carries direct
end-of-line labels, every series also carries a distinct marker shape so identity is never
color-alone, and `RESULTS.md` carries the full table of every plotted number. The
accuracy-by-ambiguity figure is drawn as small multiples (one panel per condition, two series
per panel) rather than eight series in one axes.


---

## 2026-11-20 04:10 — Phase 0 item 6, part 2: CIFAR-10 download recovered, timing run, E chosen

### The CIFAR-10 download stalled and had to be recovered

torchvision's download from `www.cs.toronto.edu` ran from 02:22 and stalled at
**164 888 576 of 170 498 071 bytes at 02:50**, then made no progress for ~20 minutes. The
process was still alive; torchvision uses `urllib` with no read timeout and no resume, so it
would have hung indefinitely.

Recovery: stopped that download, then resumed the same partial file with
`curl -L -C - --speed-limit 10240 --speed-time 60 --retry 5`, which supports HTTP range
resume and aborts-and-retries if throughput drops below 10 KB/s for 60 s. The remaining
5.5 MB came down in 34 s.

Verified before using it:

```
size 170498071 bytes
md5  c58f30108f718f92721af3b95e74349a   (== torchvision's CIFAR10.tgz_md5)
```

The archive then extracted normally and `torchvision.datasets.CIFAR10` loaded
(50000, 32, 32, 3) train / (10000, 32, 32, 3) test with the expected class order. No data was
re-downloaded from scratch and nothing was patched around the checksum.

**Note for the humans:** if the dataset ever needs re-fetching, prefer the curl command above
over torchvision's downloader; that host is slow and stalls. `STATUS.md` has the fallback.

### `python -m src.data` — test-set bookkeeping confirmed against the real dataset

```
n_test                                   10000
n_cleanlab_flagged_sent_to_mturk           275
n_label_errors_slice_b                      54
n_correct_slice_a                         9946
n_with_single_corrected_label               36
n_ambiguous_excluded_from_corrected         18   (neither 9, both/multi-label 4, tie 5)
n_flagged_but_not_confirmed_error          221
cifar10h_argmax_agreement_with_original 0.9921
torchvision_test_order_matches_label_errors  True
```

The last line is the assertion that matters: `torchvision`'s CIFAR-10 test labels are equal,
element for element, to `label-errors/original_test_labels/cifar10_test_set_original_labels.npy`.
The MTurk `id` is therefore a valid index into the test set as loaded by our own pipeline, not
just into the paper's copy of it. Artifacts written to `artifacts/test_*.npy`.

### Timing run: 2 epochs of each architecture

Measured on the 3090 at batch 512, bf16 autocast, `channels_last`, GPU-resident data. The
projection uses the **second** epoch, because the first pays cudnn autotuning and CUDA context
setup.

| model | s/epoch (steady) | first epoch | peak VRAM | params |
|---|---:|---:|---:|---:|
| VGG-11 | **1.52** | 21.8 s | 0.90 GiB | 9.2 M |
| VGG-19 | **2.83** | 4.5 s | 1.37 GiB | 20.0 M |
| ResNet-18 | **4.25** | 11.0 s | 1.56 GiB | 11.2 M |
| ResNet-50 | **14.33** | 29.3 s | 6.71 GiB | 23.5 M |

VGG-11's first epoch is the expensive one (21.8 s) because it was the first model in the
process and paid the one-off CUDA context/kernel setup; VGG-19's first epoch cost only 4.5 s
with the context already warm. In Phase 3 each run is its own process, so each pays that once
(~20 s x 40 runs = ~13 min total, included in the real-time accounting at the end).

Peak VRAM is 6.71 GiB worst case, comfortably inside the ~23 GiB usable, so the recipe does not
need to change for the A100 either.

### Projected GPU-hours against the 36 h cap

| E | Phase 2 CV | Phase 1 VGG | Phase 3 VGG (40 runs) | **primary total** | + ResNet pair | fits 36 h? |
|---:|---:|---:|---:|---:|---:|---|
| 40 | 0.19 | 0.05 | 0.93 | **1.16** | 5.33 | yes / yes |
| 50 | 0.24 | 0.06 | 1.16 | **1.46** | 6.67 | yes / yes |
| 60 | 0.28 | 0.07 | 1.39 | **1.75** | 8.00 | yes / yes |
| 70 | 0.33 | 0.08 | 1.62 | **2.04** | 9.34 | yes / yes |
| 80 | 0.38 | 0.10 | 1.85 | **2.33** | 10.67 | yes / yes |
| **100** | **0.47** | **0.12** | **2.32** | **2.91** | **13.34** | **yes / yes** |

C3/C4 are assumed to be 92% of 50k (i.e. ~8% flagged); the true `n_flagged` is not known until
Phase 2, and the projection is insensitive to it at this margin.

### Decision: E = 100

Every candidate E fits the 36 h cap with large margin — the whole project including the
secondary ResNet pair projects to **13.3 h of the 36 h budget at E=100**, and the primary pair
alone to 2.9 h. Because the budget is not the binding constraint, E was chosen against the
other criterion TASK.md gives: the accuracy targets (ResNet-18 >= 94%, VGG-11 >= 91% on
original labels). Test accuracy is monotone in E over this range for this recipe, so **E = 100,
the top of the permitted 40-100 range, gives the most headroom on those targets.**

`epochs: 100` is now written into `configs/default.yaml` and **frozen**. It was fixed before
any Phase 3 run started and will not be changed; any later change goes in `DEVIATIONS.md`.

### Phase 1 runs double as Phase 3's C1 seed-0 runs

Phase 1 trains each architecture on C1 `orig` at seed 0 with the frozen recipe. That is
bit-for-bit the same configuration as Phase 3's `<model>_orig_seed0` cells, so they are written
to those same run directories and `scripts/run_main.sh` will skip them via `done.flag` instead
of retraining. Nothing is reused across *different* configurations.

Launched at 04:16:57 via `scripts/run_phase1.sh` (added), detached, logging to
`runs/phase1.log`.


---

## 2026-11-20 04:35 — correction: Phase 1 runs will NOT be reused as Phase 3's C1 seed-0 cells

The 04:10 entry above said Phase 1's `<model>_orig_seed0` runs would double as Phase 3's C1
seed-0 cells. **That is reversed.** Phase 1 runs before Phase 2, so `artifacts/flagged_idx.npy`
does not exist yet and those runs cannot record the flagged-training-example accuracies that
TASK.md asks every Phase 3 run to save. Reusing them would leave that metric with 4 seeds for
C1 and 5 for the other conditions.

Phase 1's runs are therefore renamed to `runs/phase1_<model>_orig_seed0` once training
finishes, and Phase 3 trains all 40 of its own cells. Nothing is deleted. Extra cost ~7 min for
the VGG pair. Recorded in `DEVIATIONS.md` item 8.

Also decided before Phase 3 starts (`DEVIATIONS.md` item 9): each Phase 3 run will save
`train_preds.npy`, its argmax over all 50000 un-augmented training images, so any train-side
metric can be recomputed without retraining -- the same reasoning TASK.md gives for saving test
logits.

### Phase 1 result so far

VGG-11, C1 `orig`, seed 0, E=100: **test accuracy on original labels 92.07%**, train accuracy
on its own (original) labels 99.99%. The 92.07% clears TASK.md's >= 91% target for VGG-11, and
is far above the >= 90% "something is wrong with the pipeline" threshold. 2 min 46 s wall.


---

## 2026-11-20 04:45 — pre-flight of Phases 2 and 4 against synthetic inputs

Phase 1 occupies the GPU for ~40 min, and Phase 2's CV costs ~28 min before Phase 3 can start,
so I used the wait to exercise the Phase 2 and Phase 4 code paths on synthetic inputs in
throwaway temp directories. No real artifact was touched; the synthetic outputs were deleted
afterwards. The point was to find bugs now rather than after 40 runs.

**Phase 2 (`src/build_conditions.py`).** First attempt with deliberately over-confident
synthetic probabilities produced `n_flagged = 0`, which exercised the condition-building code
but silently skipped `make_grids` — worth knowing that the grid code only runs when something
is actually flagged. Re-ran with realistic model-like outputs (softmax of `3*onehot + N(0,1)`,
mean probability 0.555 on the given label, 2000 planted label flips):

```
n_flagged                                   2342  (4.68% of 50k)
recall of the 2000 planted flips           0.861
n_flagged_where_suggestion_equals_given        0
condition sizes   orig 50000, relabel 50000, remove_flagged 47658, remove_random 47658
grids written     flagged_grid_01..04.png (25 examples each, 100 total)
confusion matrix  diagonal 0, total == n_flagged
```

Independently re-checked invariants (not just the asserts inside `build()`): C3 and C4 are the
same size, C4 drops only non-flagged examples and exactly `n_flagged` of them, C3 contains no
flagged index, C2 is the same size as C1 and differs from it only at flagged positions, and C2's
labels at the flagged positions equal cleanlab's suggestion.

**Phase 4 (`src/analyze.py`).** Built 40 synthetic runs (2 models x 4 conditions x 5 seeds) from
the real VGG-11 logits plus noise, with a deliberately planted condition-dependent nudge toward
the original label on slice (b) for the "large" model (+1.2 logit in C1, +0.2 in C2) so the
interaction statistic had a known non-zero effect to recover. The analysis ran end to end and
recovered `interaction_C1_vs_C2 = +7.04 pp, 95% CI [-1.11, +15.19]` — correct sign and
magnitude for the planted effect, with the n=54 low-n flag applied. `RESULTS.md` generated at
275 lines with a sample size beside every number; both figures rendered.

**Figure layout fixes made as a result** (the validator checks color, not layout, so the figures
had to be rendered and looked at):

- `main_wronglabel_rate.png`: the subtitle overflowed the right edge, the C3/C4 tick labels
  collided, the legend sat on top of an error bar, and the per-bar value labels overlapped the
  error bars. Fixed by widening the figure, splitting tick labels across two lines, adding y
  headroom for a two-column legend, shortening the subtitle, and **removing the number-on-every-
  bar labels** — that is the documented anti-pattern, and `RESULTS.md` is the table view.
- `acc_by_ambiguity.png`: the x-axis label was repeated on all four panels and the title and
  subtitle crowded each other. Replaced with a single shared `supxlabel` and retuned spacing.

**Phase 1 results so far**: VGG-11 92.07%, VGG-19 93.56% test accuracy on original labels.


---

## 2026-11-20 04:58 — Phase 1 complete (sanity reproduction, seed 0, C1 `orig`, E=100)

All four architectures trained. Runs renamed to `runs/phase1_<model>_orig_seed0`
(`DEVIATIONS.md` item 8). Wall time for the four: 2389 s total.

| model | test acc, original labels | train acc, own labels | wall | s/epoch |
|---|---:|---:|---:|---:|
| VGG-11 | **92.07%** | 99.990% | 154.6 s | 1.54 |
| VGG-19 | **93.56%** | 99.990% | 313.6 s | 3.13 |
| ResNet-18 | **94.86%** | 99.998% | 448.7 s | 4.49 |
| ResNet-50 | **94.76%** | 99.998% | 1462.9 s | 14.63 |

**Against TASK.md's gates:** ResNet-18 94.86% >= the 94% target and well above the ~93%
"something is wrong" floor; VGG-11 92.07% >= the 91% target and above the ~90% floor. The
pipeline is not debugged further; Phase 2 proceeds.

Every model reaches ~99.99% accuracy on its own training labels, i.e. the training set is
fully fit at E=100 under this recipe.

### Accuracy on original vs corrected labels, and the slices

| model | acc orig (n=10000) | acc corrected (n=9982) | slice (a) (n=9946) | slice (b) predicts the original wrong label (n=54) | slice (b) mean softmax prob on that wrong label (n=54) |
|---|---:|---:|---:|---:|---:|
| VGG-11 | 92.07% | 92.30% | 92.41% | 29.63% | 0.2698 |
| VGG-19 | 93.56% | 93.77% | 93.89% | 33.33% | 0.3354 |
| ResNet-18 | 94.86% | 95.05% | 95.20% | 31.48% | 0.3329 |
| ResNet-50 | 94.76% | 94.94% | 95.08% | 35.19% | 0.3447 |

On the 36 slice-(b) examples that have a single corrected label:

| model | predicts original wrong label | predicts corrected label | predicts something else |
|---|---:|---:|---:|
| VGG-11 | 30.56% | 61.11% | 8.33% |
| VGG-19 | 30.56% | 61.11% | 8.33% |
| ResNet-18 | 30.56% | 52.78% | 16.67% |
| ResNet-50 | 36.11% | 55.56% | 8.33% |

All slice-(b) numbers rest on 54 (or 36) examples and are **low-n**; a single example moves the
54-example rate by 1.85 pp and the 36-example rate by 2.78 pp. They are seed-0 single runs with
no error bars. Phase 3's 5 seeds plus the bootstrap are what these become.

The exclusion TASK.md asks about: **18 of the 54 were excluded** from every corrected-label
number because they have no single corrected label (9 "neither", 4 multi-label, 5 ties), so
accuracy on corrected labels is over 9982 of the 10000 test examples.

### Prevalence sweep (`figures/phase1_prevalence.png`, `artifacts/phase1_metrics.json`)

16 prevalence points from the natural 0.361% (n=9982 retained) up to 15.0% (n=240 retained),
100 random removal draws at each, the same draws reused for every model. Accuracy is against
corrected labels, so the sweep uses the 36 usable slice-(b) examples.

Endpoints:

| prevalence | n retained | VGG-11 | VGG-19 | ResNet-18 | ResNet-50 |
|---|---:|---:|---:|---:|---:|
| 0.361% (natural) | 9982 | 92.30% | 93.77% | 95.05% | 94.94% |
| 15.0% | 240 | 87.60% | 88.68% | 88.68% | 89.11% |

**Where the smaller model overtakes the larger one** (the quantity TASK.md asks to record),
taken as a sign change of (large - small) across the grid:

- **VGG-11 never overtakes VGG-19** anywhere in 0.361%-15%. The gap narrows from 1.47 pp at
  natural prevalence to 1.08 pp at 15%, but does not close.
- **ResNet-18 vs ResNet-50 cross twice**, between 2% and 3% and again between 9% and 10%. The
  gaps at those crossings are tiny -- 0.012 pp and 0.083 pp before the sign change, 0.088 pp
  and 0.033 pp after -- i.e. the two curves are within a hundredth of a percentage point of
  each other there, which is well inside the spread of the 100 draws. Note also that ResNet-50
  already starts *below* ResNet-18 on the full test set (94.76% vs 94.86%), so this pair is not
  cleanly ordered by capacity to begin with.

No interpretation of any of this is offered here; it is the students' to write.

### Figure note

The four end-of-line labels collided where VGG-19 and ResNet-18 converge at the right edge.
`plot_prevalence` now nudges overlapping end labels apart vertically. Caught by rendering the
figure and looking at it -- the palette validator checks color, not layout.


---

## 2026-11-20 05:05 — Phase 2 launched; a real bug in the native-Windows background launcher

Launched `scripts/run_remaining.sh --with-secondary` detached via
`scripts/launch_background.ps1`, which chains Phase 2 -> sanity gate -> Phase 3 (primary pair
first, then the secondary ResNet pair) -> Phase 4, so the remaining ~13 h runs unattended.

**The first launch silently did nothing.** The process was created, a PID was written, both log
files were created at zero bytes, and the process was gone seconds later with no error anywhere.

Cause: **Windows PowerShell 5.1's `Start-Process` joins an `-ArgumentList` *array* with spaces
and does not re-quote the elements.** The launcher passed an array whose second element was
`cd '<repo path containing a space>' && ./scripts/run_remaining.sh --with-secondary`. That
reached bash as bare space-separated words, so bash ran the command `cd` and took everything
after it as `$0 $1 ...`. It exited instantly, successfully, and silently. Running the identical
command by hand worked, which is what made it confusing: the command was fine, the *argument
passing* was not.

Fix, in `scripts/launch_background.ps1`:

- build the command line as **one pre-quoted string** rather than an array;
- set the working directory with `-WorkingDirectory` instead of an embedded `cd`, so no path
  containing a space has to survive the round trip;
- drop the `-l` login shell, which was never needed;
- and, so this can never fail silently again, the launcher now sleeps 3 s, checks
  `$p.HasExited`, and prints the exit code plus the tail of both logs if the process is already
  gone.

This is exactly the failure mode TASK.md's "there is no `nohup` on native Windows" warning is
about, and it would have been far more expensive to discover after walking away from a 13 h
job. Verified fixed: the relaunch is running Phase 2's cross-validation.

**Phase 2 progress at the time of writing**: fold 0 of 5, ResNet-18 on 40000 training examples,
3.4 s/epoch (vs 4.25 s/epoch on the full 50000, as expected for 80% of the data). Projected CV
time 5 x 100 x 3.4 s = ~28 min.


---

## 2026-11-20 05:31 — Phase 2 complete: confident learning on the training set

### 1. 5-fold stratified CV, ResNet-18, same recipe, same E=100, seed 0

Perfect stratification: every fold trains on 40000 and holds out 10000, with exactly 1000 per
class held out, and every training example is held out exactly once (checked before running).
Wall time 1749.5 s (29 min), 3.43 s/epoch on 40k (vs 4.25 s/epoch on 50k, as expected).

| fold | held-out acc | final train acc (augmented) |
|---|---:|---:|
| 0 | 0.9454 | 0.99995 |
| 1 | 0.9434 | 0.99995 |
| 2 | 0.9384 | 0.99995 |
| 3 | 0.9417 | 0.99995 |
| 4 | 0.9397 | 0.99980 |

**Mean held-out accuracy 0.94172**; overall out-of-sample accuracy over all 50000 is the same
0.94172 by construction. For reference, Phase 1's ResNet-18 trained on the full 50000 reached
0.9486 on the CIFAR-10 *test* set, so the CV models are about 0.7 pp weaker, which is the
expected cost of training on 80% of the data.

Out-of-sample probabilities → `artifacts/train_pred_probs.npy` (50000x10, float32, rows sum
to 1 within 1e-4). Per-fold detail in `artifacts/train_pred_probs_summary.json`.

### 2. `cleanlab.filter.find_label_issues(labels, pred_probs)` with defaults

cleanlab 2.9.0, no arguments beyond the two required ones, as TASK.md specifies.

**1322 of the 50000 training examples flagged (2.64%).** Indices →
`artifacts/flagged_idx.npy`; suggested label = argmax of the out-of-sample probabilities →
`artifacts/suggested_labels.npy`.

**0 of the 1322 have a suggestion equal to their given label**, so C2 relabels all 1322 and
none of the relabelings is a no-op.

Worth recording for context, not as a judgement: 2.64% is lower than the ~5% rate Northcutt et
al. report for the CIFAR-10 *train* set. The two numbers come from different predictors — our
CV model is a 94.2%-out-of-sample ResNet-18, whereas the paper's CIFAR-10 probabilities come
from their own cross-validated models — and confident learning flags fewer examples as the
predictor gets better calibrated on the clean majority. The downstream design does not depend
on matching their count; C3 and C4 are matched to *our* 1322 either way.

### 3. The four conditions → `artifacts/conditions/`

| condition | n | labels |
|---|---:|---|
| C1 `orig` | 50000 | original |
| C2 `relabel` | 50000 | original, with all 1322 flagged set to cleanlab's suggestion |
| C3 `remove_flagged` | 48678 | original, the 1322 flagged removed |
| C4 `remove_random` | 48678 | original, 1322 **non-flagged** removed at random (RNG seed 12345) |

C3 and C4 are the same size (48678 = 50000 − 1322), C4's dropped set is disjoint from the
flagged set, and C1's labels are identical to torchvision's. All asserted in
`build_conditions.py` and re-checked independently by the Phase 2 → Phase 3 sanity gate, which
**passed**.

### 4. Where the flagged examples are

Per class, by **given** label:

| class | flagged | of | rate |
|---|---:|---:|---:|
| cat | 301 | 5000 | 6.02% |
| dog | 282 | 5000 | 5.64% |
| bird | 188 | 5000 | 3.76% |
| deer | 131 | 5000 | 2.62% |
| horse | 99 | 5000 | 1.98% |
| airplane | 84 | 5000 | 1.68% |
| frog | 78 | 5000 | 1.56% |
| automobile | 57 | 5000 | 1.14% |
| truck | 53 | 5000 | 1.06% |
| ship | 49 | 5000 | 0.98% |

Class-confusion matrix of the flagged examples, **rows = given label, columns = cleanlab's
suggestion** (also saved as `artifacts/flagged_confusion_given_to_suggested.npy`):

```
given\sugg  airpl autom  bird   cat  deer   dog  frog horse  ship truck
  airplane      0     2    27    14     3     6     3     4    18     7
automobile      4     0     1     7     0     1     0     0     4    40
      bird     50     0     0    44    28    29    25    11     1     0
       cat     10     0    31     0    30   189    25    11     0     5
      deer      6     0    30    40     0    27    11    16     1     0
       dog      4     0    20   195    28     0     6    28     1     0
      frog      6     0    26    25     8    12     0     1     0     0
     horse      7     0    13    29    25    23     0     0     0     2
      ship     31     3     7     1     0     1     1     0     0     5
     truck     14    26     3     3     0     0     2     0     5     0
```

The matrix is diagonal-free by construction (a suggestion equal to the given label would be a
no-op, and there are none). The largest single cells are dog→cat (195) and cat→dog (189);
bird→airplane (50), ship→airplane (31) and automobile→truck (40) are the next largest. The
flagged set is concentrated in the animal classes: cat, dog and bird alone account for 771 of
the 1322 (58%).

No interpretation of this structure is offered here.

### 5. Image grids for hand inspection

`artifacts/flagged_grid_01.png` … `_04.png` — 100 randomly chosen flagged training examples
(fixed seed 7), 25 per sheet, each captioned with its training index, its given label and
cleanlab's suggestion. The accompanying `artifacts/flagged_grid_contents.json` lists the same
100 as text.

**These are for the humans to judge. I have deliberately not classified any of them.**

The first rendering had the three-line captions crowding the image above, so the per-row height
and `hspace` were increased and the four PNGs regenerated from the already-saved
`flagged_idx.npy` / `suggested_labels.npy` — `make_grids` was called directly rather than
rerunning `build()`, so the condition files Phase 3 was already consuming were not touched. The
sample is identical; only the layout changed.

### Phase 3 started 05:30:58

The sanity gate reported `n_flagged = 1322 (2.64%)` and **GATE PASS**, so the chained runner
moved straight on to Phase 3 with the primary VGG pair first.

## 2026-12-11 23:30 — Phase 3 interrupted by a Windows Update restart; resumed

**What happened.** `runs/main.log` stops at 2026-11-20 06:25:04, three epochs into
`vgg19_orig_seed0` (epoch 3/100, train acc 0.709). The runner's PID 10896 (from `runs/main.pid`)
no longer exists, and `runs/main.err.log` is empty: no Python error, no failure line, nothing
in `runs/failures.log`. The first guess was sleep, a reboot or a logoff. The System event log
settles it: a **Windows Update automatic restart**.

- 06:25:05 — event 1074: `MoUsoCoreWorker.exe` initiates a planned restart as SYSTEM
  (reason code 0x80020010, "Service Pack (planned)"). That is the same second the log ends.
- 06:27:27 — event 1074: `TrustedInstaller.exe` initiates a second restart (0x80020003).
- 06:27:33 — shutdown; 06:27:54 — boot; 06:28:33 — KB5132057 (26300.10075) and
  KB5137006 (.NET) reported installed.

It was not idle sleep. The power settings (checked, not changed) are: sleep after **never** on
AC and 10 min on DC; hibernate **never** on both; S3 and hibernate are available on this
machine. Windows Update active hours are 14:00–07:00, so the restart happened inside them.
No restart is pending now (`RebootRequired` and CBS `RebootPending` are both absent).
Preventing a repeat (pausing updates, etc.) is left to the humans.

**Recovery.**
1. The 20 finished VGG-11 runs (all with `done.flag`) were committed first (`7863c58`).
2. `runs/vgg19_orig_seed0/` held only a three-row `train_log.csv` and no `done.flag`, so it was
   not a finished run. It was deleted and will be retrained from scratch.
3. The old log was kept as `runs/main_2026-11-20.log`.
4. The rest of the work is relaunched with the new `scripts/run_resume.sh`, not
   `run_remaining.sh`, because that script reruns Phase 2's `build_conditions` and would
   rewrite the condition files the finished runs were trained on. Order: the rest of the VGG
   pair (20 VGG-19 runs) → `src.analyze --models vgg11 vgg19` (early RESULTS.md + figures,
   also copied to `artifacts/early_vgg/`) → the 40 ResNet runs → full `src.analyze`.
   `src.analyze` already handles a model subset (`--models`, and it drops incomplete pairs),
   so it was not modified.

2026-12-12: Git history squashed into a single commit; the commit hashes recorded in older LOG.md entries, in STATUS.md and in each run's `config.json` (`git_commit`) refer to the local branch `backup-history` (old `main`, tip `e7d0586`).

## 2026-12-12 14:05 — Second Windows Update restart; resumed with `run_finish.sh`

**What happened.** `runs/main.log` stops at 07:29:09, epoch 93/100 of `resnet50_relabel_seed3`.
The System event log shows event 1074 at 07:29:08: `MoUsoCoreWorker.exe` initiated a planned
restart as SYSTEM ("Service Pack (planned)"), the same cause as 2026-11-20. Event log stopped
07:29:21, boot 07:29:44. The `fork: retry: Resource temporarily unavailable` /
`exit code 0xC000026B` lines in `runs/main.err.log` were written during shutdown; no run failed
and `runs/failures.log` does not exist.

**State at the restart.** 68/80 Phase 3 runs had `done.flag`: VGG-11 20, VGG-19 20,
ResNet-18 20, ResNet-50 8 (`orig` seeds 0–4, `relabel` seeds 0–2).

**Recovery.**
1. `runs/resnet50_relabel_seed3/` (only `train_log.csv`, no `done.flag`) deleted; it retrains
   from scratch.
2. Old logs kept as `runs/main_2026-12-12a.log` and `runs/main_2026-12-12a.err.log`.
3. New `scripts/run_finish.sh`: `run_main.sh --with-secondary` then the final `src.analyze`.
   It is `run_resume.sh` without the already-done early VGG analysis, and does not rerun
   Phase 2. Launched 14:03:40 via `scripts/launch_background.ps1` (PID in `runs/main.pid`);
   confirmed it skipped all 68 finished runs and started `resnet50_relabel_seed3` epoch 1.
4. ETA: 12 runs × ~24.75 min → final `RESULTS.md` ~19:00 on 2026-12-12.

Windows Update was not paused; that is left to the humans.

## 2026-12-12 18:53 — Phase 3 and final Phase 4 complete

`scripts/run_finish.sh` trained the remaining 12 ResNet-50 runs with no failures
(`runs/failures.log` does not exist, `runs/main.err.log` is empty), then ran the full
`src.analyze`: `=== ALL DONE 2026-12-12 18:53:29 ===`. 80/80 Phase 3 runs have `done.flag`.
Final outputs: `RESULTS.md`, `artifacts/phase4_results.json`, `figures/main_wronglabel_rate.png`,
`figures/main_wronglabel_rate_resnet.png`, `figures/acc_by_ambiguity.png`,
`figures/acc_by_ambiguity_resnet.png`.

---

## 2026-12-17 — Final repository synchronization

All 80 main training runs and the final Phase 4 analysis outputs were synchronized with the shared GitHub repository.

The final Experiment 1 artifacts include:

- 20 VGG-11 runs
- 20 VGG-19 runs
- 20 ResNet-18 runs
- 20 ResNet-50 runs
- Final numerical results and statistical analysis
- Saved test logits and training predictions
- Experimental figures and structured result files

The repository's Git history was rewritten with team agreement to update commit metadata. The original history was preserved in a local Git bundle. Existing commit hashes recorded in earlier log entries and run configurations may therefore differ from those in the current repository.

The history rewrite preserved the existing committed file contents. The remaining ResNet experiment artifacts and final analysis outputs were subsequently committed and pushed to the shared repository in commit `3f8f222`.

No experimental results, training configurations, or numerical values were changed as part of the Git history rewrite.