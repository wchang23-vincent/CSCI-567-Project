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
