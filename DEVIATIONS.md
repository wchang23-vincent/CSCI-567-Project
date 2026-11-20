# DEVIATIONS.md

Any change to the plan in `TASK.md` **after Phase 3 starts** goes here with its reason, per the
course rules. Also recorded here: anything about the plan that had to be resolved because
`TASK.md` under-specified it, and any split of runs across machines.

Phase 3 had not started at the time of the entries below; they are recorded here anyway so the
humans have one place to look for every departure from a literal reading of `TASK.md`.

---

## Pre-Phase-3 clarifications (not deviations from the plan, but choices TASK.md left open)

### 1. WSL2 route not taken — native Windows instead

`TASK.md` says to prefer WSL2 if it is installed and sees the GPU. **WSL2 is not installed on
this machine** (`wsl.exe --status` reports the Windows Subsystem for Linux is not installed).
Installing it needs a reboot and an admin decision, so I stayed on native Windows and followed
the fallback `TASK.md` specifies: detached background launch via PowerShell
`Start-Process -WindowStyle Hidden` with output redirected to a log file, and
`if __name__ == "__main__":` guards on every entry point. See `LOG.md` 2026-11-20 02:15.

### 2. Definition of "Northcutt et al. found this example mislabeled"

The `cleanlab/label-errors` repo ships no boolean error flag, only the raw 5-worker MTurk votes,
so the rule had to be reconstructed. I enumerated candidate consensus rules and adopted the one
that reproduces the paper's published CIFAR-10 count of 54 exactly:

> an example is a label error iff at most 2 of the 5 workers chose the given label.

The full enumeration (six candidate rules and the counts each produces) is in `LOG.md`
2026-11-20 02:20. This was fixed **before** any model was trained, so it is not a
post-hoc choice.

### 3. Slice (b) has 54 examples but only 36 corrected labels

Of the 54 confirmed errors, 36 have a single corrected label (`guessed` is the strict winner
among the non-`given` options). The other 18 do not: 9 where workers said the image is
*neither* class, 4 marked as containing *both* classes (multi-label), and 5 where the
non-`given` votes tie.

Consequences, applied consistently everywhere:

- The **original-wrong-label rate** — the pre-registered key quantity — needs no corrected
  label, so it is computed on all **54**.
- Any **corrected-label** metric is computed on the **36**, and `RESULTS.md` reports that n
  beside the number.
- **Accuracy on corrected labels** over the whole test set uses 10000 − 18 = **9982** examples
  (the 18 are dropped, as the paper likewise drops multi-label/neither examples).

Both the 54- and 36-example versions of the slice-(b) metrics are reported, so nothing is
hidden by this choice.

### 4. Phase 1 prevalence grid cannot start at 0%

`TASK.md` asks for prevalence "0% → 15% in steps". 0% is unattainable: the analysis removes
only *correctly labeled* examples, so the mislabeled examples are always retained and the
prevalence has a floor. The lowest reachable value is the natural prevalence of the usable test
set, 36/9982 = **0.361%**. The grid therefore runs
`[natural, 1%, 2%, ..., 15%]`, and the realized prevalence is reported at every point.

The prevalence analysis uses the 36 corrected-label examples (not all 54), because it measures
*accuracy against corrected labels*, which is undefined for the other 18.

### 5. Ambiguity bins are not plain entropy quantiles

`TASK.md` suggests "entropy quantiles (e.g.)". Plain quantiles are degenerate here: **4393 of
the 10000** test images have zero CIFAR-10H human entropy, so every quantile edge below the
44th percentile is 0 and four of five bins would be identical. Instead bin 0 holds the
unanimous images and bins Q1–Q4 are quartiles of the 5607 non-unanimous ones. Realized edges
and per-bin n are reported in `RESULTS.md`.

### 6. Test logits are evaluated in fp32, not bf16

Training uses bf16 autocast as `TASK.md` requires. The final test-set forward pass is run in
fp32 so the saved logits — and the softmax probabilities Phase 4 needs for the "mean
probability on the original wrong label" metric — are not quantized to bf16's ~3 significant
digits. This affects evaluation only, never training, and is applied identically to every run.

### 7. Extra source files beyond the layout in TASK.md

`TASK.md` lists the `src/` modules to create. Two more were added because they are genuinely
separate jobs and putting them in the listed files would have made those files worse:

- `src/timing.py` — the Phase 0 timing run and GPU-hour projection.
- `src/viz.py` — shared figure styling and the colorblind-validated palette, imported by both
  `evaluate.py` and `analyze.py`.

The Phase 1 prevalence analysis lives in `src/evaluate.py` (via `--phase1`) rather than its own
file, to keep to the listed layout.

---

## Deviations after Phase 3 started

*(none yet)*

---

## Machine split

All runs so far: single machine, the local RTX 3090. If any run moves to the course A100 40GB,
it gets listed here with which runs ran where. Every run's `config.json` records its own GPU
name, driver, CUDA and library versions independently of this file.
