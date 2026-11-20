"""Metric definitions over saved test logits, plus the Phase 1 prevalence analysis.

Every metric in the project is computed here from `runs/*/test_logits.npy`, so nothing needs
retraining to be recomputed.

Usage:
    python -m src.evaluate --phase1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ARTIFACTS, REPO, load_cifar10_numpy  # noqa: E402

RUNS = REPO / "runs"
FIGURES = REPO / "figures"

# Phase 1 prevalence grid. 0% is unattainable: the mislabeled examples are never removed, so
# the lowest reachable prevalence is the natural one (36/9982 = 0.361%). The grid therefore
# starts at the natural prevalence and then steps 1%..15%.
PREVALENCE_STEPS = [0.01 * i for i in range(1, 16)]
N_DRAWS = 100
PREVALENCE_DRAW_SEED = 20261120

# Phase 1 runs are namespaced so Phase 3 trains its own cells (DEVIATIONS.md item 8).
PHASE1_PREFIX = "phase1_"


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_slices() -> dict:
    """Test-set slice bookkeeping produced by src/data.py."""
    need = [
        "test_error_idx", "test_correct_idx", "test_corrected_idx",
        "test_corrected_labels_at_idx", "test_corrected_full",
        "test_ambiguous_idx", "test_flagged_not_error_idx",
    ]
    missing = [n for n in need if not (ARTIFACTS / f"{n}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"missing artifacts {missing}; run `python -m src.data` first")
    d = {n: np.load(ARTIFACTS / f"{n}.npy") for n in need}
    raw = load_cifar10_numpy()
    d["test_y"] = raw["test_y"]
    assert len(d["test_error_idx"]) + len(d["test_correct_idx"]) == 10000
    return d


# --------------------------------------------------------------------------------------- #
# per-run metrics
# --------------------------------------------------------------------------------------- #
def run_metrics(logits: np.ndarray, sl: dict) -> dict:
    """All Phase 4 point metrics for one run's test logits."""
    y = sl["test_y"]
    pred = logits.argmax(1)
    probs = softmax(logits)

    b = sl["test_error_idx"]            # slice (b): mislabeled, n = 54
    a = sl["test_correct_idx"]          # slice (a): correctly labeled, n = 9946
    cor_idx = sl["test_corrected_idx"]  # subset of (b) with a single corrected label, n = 36
    cor_lab = sl["test_corrected_labels_at_idx"]
    corrected_full = sl["test_corrected_full"]

    # Accuracy on corrected labels: over the whole test set minus the examples with no single
    # corrected label (the paper likewise drops multi-label/neither examples).
    keep = np.ones(10000, dtype=bool)
    keep[sl["test_ambiguous_idx"]] = False

    m = {
        "acc_original_labels": float((pred == y).mean()),
        "n_acc_original_labels": 10000,
        "acc_corrected_labels": float((pred[keep] == corrected_full[keep]).mean()),
        "n_acc_corrected_labels": int(keep.sum()),
        "acc_slice_a_correct": float((pred[a] == y[a]).mean()),
        "n_slice_a": int(len(a)),
        # ---- slice (b): the key quantities ----
        "b_rate_original_wrong_label": float((pred[b] == y[b]).mean()),
        "b_mean_prob_original_wrong_label": float(probs[b, y[b]].mean()),
        "n_slice_b": int(len(b)),
        "b36_rate_original_wrong_label": float((pred[cor_idx] == y[cor_idx]).mean()),
        "b36_rate_corrected_label": float((pred[cor_idx] == cor_lab).mean()),
        "b36_rate_other": float(
            ((pred[cor_idx] != cor_lab) & (pred[cor_idx] != y[cor_idx])).mean()
        ),
        "b36_mean_prob_original_wrong_label": float(probs[cor_idx, y[cor_idx]].mean()),
        "b36_mean_prob_corrected_label": float(probs[cor_idx, cor_lab].mean()),
        "n_slice_b_with_corrected": int(len(cor_idx)),
    }
    return m


# --------------------------------------------------------------------------------------- #
# Phase 1: increase noise prevalence
# --------------------------------------------------------------------------------------- #
def prevalence_curve(
    logits_by_model: dict[str, np.ndarray], sl: dict
) -> dict:
    """Paper's 'increase noise prevalence' analysis.

    The usable test set is the 9946 correctly-labeled examples plus the 36 mislabeled examples
    that have a single corrected label (the 18 ambiguous/multi-label ones are dropped, since
    accuracy against a corrected label is undefined for them). At each target prevalence p we
    keep all 36 mislabeled examples and randomly retain
        n_keep = round(36 * (1 - p) / p)
    correctly-labeled examples, then compute accuracy against corrected labels. Averaged over
    `N_DRAWS` independent removal draws, with the same draws reused for every model so the
    models are compared on identical subsets.
    """
    y = sl["test_y"]
    corrected_full = sl["test_corrected_full"]
    a = sl["test_correct_idx"]
    b36 = sl["test_corrected_idx"]
    n_b = len(b36)
    n_a = len(a)

    natural = n_b / (n_b + n_a)
    grid = [natural] + [p for p in PREVALENCE_STEPS]

    rng = np.random.default_rng(PREVALENCE_DRAW_SEED)
    correct_map = {
        name: (lg.argmax(1) == corrected_full) for name, lg in logits_by_model.items()
    }

    rows = []
    for p in grid:
        n_keep = int(round(n_b * (1.0 - p) / p))
        n_keep = min(n_keep, n_a)
        per_model_draws: dict[str, list[float]] = {k: [] for k in logits_by_model}
        for _ in range(N_DRAWS):
            if n_keep == n_a:
                keep_a = a
            else:
                keep_a = rng.choice(a, size=n_keep, replace=False)
            sub = np.concatenate([keep_a, b36])
            for name, ok in correct_map.items():
                per_model_draws[name].append(float(ok[sub].mean()))
        row = {
            "target_prevalence": p,
            "n_correct_kept": n_keep,
            "n_mislabeled": n_b,
            "n_total": n_keep + n_b,
            "actual_prevalence": n_b / (n_keep + n_b),
        }
        for name, v in per_model_draws.items():
            row[f"{name}_mean_acc"] = float(np.mean(v))
            row[f"{name}_std_acc"] = float(np.std(v))
            row[f"{name}_sem_acc"] = float(np.std(v) / np.sqrt(N_DRAWS))
        rows.append(row)

    return {
        "natural_prevalence": natural,
        "n_draws": N_DRAWS,
        "draw_seed": PREVALENCE_DRAW_SEED,
        "n_mislabeled_used": n_b,
        "n_ambiguous_dropped": int(len(sl["test_ambiguous_idx"])),
        "models": list(logits_by_model),
        "rows": rows,
    }


def find_crossovers(curve: dict, small: str, large: str) -> list[dict]:
    """Prevalences at which `small` overtakes `large` (sign change of large - small)."""
    out = []
    rows = curve["rows"]
    for i in range(1, len(rows)):
        d0 = rows[i - 1][f"{large}_mean_acc"] - rows[i - 1][f"{small}_mean_acc"]
        d1 = rows[i][f"{large}_mean_acc"] - rows[i][f"{small}_mean_acc"]
        if d0 > 0 >= d1:
            out.append({
                "between_prevalence": [
                    rows[i - 1]["actual_prevalence"], rows[i]["actual_prevalence"]
                ],
                "gap_before_large_minus_small": d0,
                "gap_after_large_minus_small": d1,
            })
    return out


def plot_prevalence(curve: dict, path: Path) -> None:
    from src import viz
    viz.apply_style()
    import matplotlib.pyplot as plt

    rows = curve["rows"]
    x = np.array([r["actual_prevalence"] for r in rows]) * 100.0
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    ends: list[tuple[float, str, str]] = []
    for i, name in enumerate(curve["models"]):
        mean = np.array([r[f"{name}_mean_acc"] for r in rows]) * 100.0
        sem = np.array([r[f"{name}_sem_acc"] for r in rows]) * 100.0
        c = viz.color_for(i)
        ax.errorbar(
            x, mean, yerr=1.96 * sem, marker=viz.marker_for(i), capsize=2.5,
            color=c, ecolor=c, label=name,
        )
        ends.append((float(mean[-1]), name, c))

    # Direct end-of-line labels: relief for the low-contrast slots, so identity is never
    # carried by color alone. Curves can converge at the right edge, so nudge labels apart
    # vertically when they would overlap.
    span = max(e[0] for e in ends) - min(e[0] for e in ends)
    gap = max(0.035 * (ax.get_ylim()[1] - ax.get_ylim()[0]), 0.02 * max(span, 1.0))
    placed: list[float] = []
    for yv, name, c in sorted(ends):
        if placed and yv - placed[-1] < gap:
            yv = placed[-1] + gap
        placed.append(yv)
        ax.annotate(
            name, (x[-1], yv), textcoords="offset points", xytext=(7, 0),
            va="center", fontsize=9, color=viz.TEXT_SECONDARY,
        )

    ax.set_xlabel("prevalence of originally-mislabeled examples in the test set (%)")
    ax.set_ylabel("accuracy against corrected labels (%)")
    ax.set_title(
        "Phase 1: accuracy against corrected labels vs label-error prevalence "
        "(C1 orig, seed 0)",
        loc="left", pad=20,
    )
    ax.text(
        0.0, 1.015,
        f"all {curve['n_mislabeled_used']} corrected-label examples kept at every point; "
        f"{curve['n_draws']} removal draws; bars = 95% CI of the mean",
        transform=ax.transAxes, fontsize=8.5, color=viz.TEXT_SECONDARY, va="bottom",
    )
    ax.margins(x=0.09)
    ax.legend(title="model", loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def phase1(models: list[str]) -> dict:
    sl = load_slices()
    logits_by_model: dict[str, np.ndarray] = {}
    for m in models:
        # Phase 1 runs live under their own `phase1_` prefix so Phase 3 trains all 40 of its
        # own cells; see DEVIATIONS.md item 8 for why they are not shared.
        p = RUNS / f"{PHASE1_PREFIX}{m}_orig_seed0" / "test_logits.npy"
        if not p.exists():
            print(f"(skip {m}: {p} not found)")
            continue
        lg = np.load(p)
        assert lg.shape == (10000, 10), lg.shape
        logits_by_model[m] = lg
    if not logits_by_model:
        raise SystemExit("no Phase 1 runs found under runs/*_orig_seed0/")

    per_model = {m: run_metrics(lg, sl) for m, lg in logits_by_model.items()}
    curve = prevalence_curve(logits_by_model, sl)

    cross = {}
    for small, large in (("vgg11", "vgg19"), ("resnet18", "resnet50")):
        if small in logits_by_model and large in logits_by_model:
            cross[f"{small}_overtakes_{large}"] = find_crossovers(curve, small, large)

    plot_prevalence(curve, FIGURES / "phase1_prevalence.png")

    out = {
        "per_model_metrics": per_model,
        "prevalence_curve": curve,
        "crossovers": cross,
        "n_excluded_no_single_corrected_label": int(len(sl["test_ambiguous_idx"])),
    }
    with open(ARTIFACTS / "phase1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {ARTIFACTS / 'phase1_metrics.json'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument(
        "--models", nargs="*", default=["vgg11", "vgg19", "resnet18", "resnet50"]
    )
    args = ap.parse_args()
    if args.phase1:
        out = phase1(list(args.models))
        print(json.dumps(out["per_model_metrics"], indent=2))
        print(json.dumps(out["crossovers"], indent=2))
    else:
        ap.error("nothing to do: pass --phase1")


if __name__ == "__main__":
    main()
