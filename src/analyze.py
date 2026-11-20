"""Phase 4: read every run's test logits and produce RESULTS.md plus the figures.

Numbers only. This module deliberately contains no interpretation of the results: the students
write the analysis and conclusions themselves (TASK.md, course rules).

Usage:
    python -m src.analyze
    python -m src.analyze --bootstrap 10000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import viz  # noqa: E402
from src.data import ARTIFACTS, CLASSES, REPO, load_cifar10h  # noqa: E402
from src.evaluate import FIGURES, RUNS, load_slices, softmax  # noqa: E402
from src.train import load_config  # noqa: E402

CONDS = ("orig", "relabel", "remove_flagged", "remove_random")
COND_LABEL = {
    "orig": "C1 orig",
    "relabel": "C2 relabel",
    "remove_flagged": "C3 remove_flagged",
    "remove_random": "C4 remove_random",
}
PAIRS = {"vgg": ("vgg11", "vgg19"), "resnet": ("resnet18", "resnet50")}
LOW_N = 100
BOOTSTRAP_SEED = 987654321
N_AMBIGUITY_BINS = 4   # quartiles of the non-unanimous images, plus a unanimous bin


# --------------------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------------------- #
def collect_logits(models: list[str]) -> dict[tuple[str, str], dict[int, np.ndarray]]:
    """{(model, cond): {seed: logits}} for every finished run found on disk."""
    out: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d / "done.flag").exists():
            continue
        lg_path = d / "test_logits.npy"
        if not lg_path.exists():
            continue
        name = d.name
        try:
            model, rest = name.split("_", 1)
            cond, seed_s = rest.rsplit("_seed", 1)
            seed = int(seed_s)
        except ValueError:
            continue
        if model not in models or cond not in CONDS:
            continue
        lg = np.load(lg_path)
        assert lg.shape == (10000, 10), (name, lg.shape)
        out.setdefault((model, cond), {})[seed] = lg
    return out


# --------------------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------------------- #
def bootstrap_cells(
    cell_mats: dict, n_boot: int, rng: np.random.Generator, chunk: int = 400
) -> dict:
    """Joint bootstrap over seeds and test examples.

    `cell_mats` maps a cell key to an (n_seeds, n_ex) matrix of per-example values on one
    slice; every cell must share the same slice and the same example ordering. For each
    replicate we draw ONE example resample and ONE seed resample and apply both to every
    cell, so differences and interactions between cells are computed within a replicate --
    that is what makes the CI of a difference correct.

    Returns {cell: (n_boot,) array of replicate values}.
    """
    keys = list(cell_mats)
    n_seeds, n_ex = cell_mats[keys[0]].shape
    for k in keys:
        assert cell_mats[k].shape == (n_seeds, n_ex), (k, cell_mats[k].shape)

    out = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        # example resample, expressed as multinomial counts so the inner reduction is a matmul
        idx = rng.integers(0, n_ex, size=(b, n_ex))
        flat = (idx + (np.arange(b) * n_ex)[:, None]).ravel()
        counts = np.bincount(flat, minlength=b * n_ex).reshape(b, n_ex).astype(np.float64)
        seed_draw = rng.integers(0, n_seeds, size=(b, n_seeds))
        for k in keys:
            v = (cell_mats[k] @ counts.T) / n_ex                  # (n_seeds, b)
            out[k][done : done + b] = np.take_along_axis(v.T, seed_draw, axis=1).mean(1)
        done += b
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def fmt(mean: float, sd: float, lo: float, hi: float, n: int, pct: bool = True) -> str:
    s = 100.0 if pct else 1.0
    u = "%" if pct else ""
    flag = "  **low-n**" if n < LOW_N else ""
    return (
        f"{mean*s:.2f}{u} ± {sd*s:.2f} "
        f"[{lo*s:.2f}, {hi*s:.2f}] (n={n}){flag}"
    )


# --------------------------------------------------------------------------------------- #
# per-example value matrices
# --------------------------------------------------------------------------------------- #
def build_matrices(
    runs: dict, sl: dict, seeds: list[int]
) -> tuple[dict[str, dict], dict[str, int]]:
    """For each metric, a dict {cell: (n_seeds, n_ex)} plus the slice size."""
    y = sl["test_y"]
    corrected_full = sl["test_corrected_full"]
    a = sl["test_correct_idx"]
    b = sl["test_error_idx"]
    b36 = sl["test_corrected_idx"]
    b36_lab = sl["test_corrected_labels_at_idx"]
    keep = np.ones(10000, dtype=bool)
    keep[sl["test_ambiguous_idx"]] = False
    keep_idx = np.flatnonzero(keep)

    metrics: dict[str, dict] = {
        "acc_original": {}, "acc_corrected": {}, "acc_slice_a": {},
        "b_wrong_rate": {}, "b_prob_wrong": {},
        "b36_wrong_rate": {}, "b36_corrected_rate": {}, "b36_other_rate": {},
        "b36_prob_wrong": {}, "b36_prob_corrected": {},
    }
    sizes = {
        "acc_original": 10000, "acc_corrected": int(keep.sum()),
        "acc_slice_a": len(a),
        "b_wrong_rate": len(b), "b_prob_wrong": len(b),
        "b36_wrong_rate": len(b36), "b36_corrected_rate": len(b36),
        "b36_other_rate": len(b36), "b36_prob_wrong": len(b36),
        "b36_prob_corrected": len(b36),
    }

    for cell, by_seed in runs.items():
        rows: dict[str, list[np.ndarray]] = {k: [] for k in metrics}
        for s in seeds:
            lg = by_seed[s]
            pred = lg.argmax(1)
            pr = softmax(lg)
            rows["acc_original"].append((pred == y).astype(np.float64))
            rows["acc_corrected"].append(
                (pred[keep_idx] == corrected_full[keep_idx]).astype(np.float64)
            )
            rows["acc_slice_a"].append((pred[a] == y[a]).astype(np.float64))
            rows["b_wrong_rate"].append((pred[b] == y[b]).astype(np.float64))
            rows["b_prob_wrong"].append(pr[b, y[b]])
            rows["b36_wrong_rate"].append((pred[b36] == y[b36]).astype(np.float64))
            rows["b36_corrected_rate"].append((pred[b36] == b36_lab).astype(np.float64))
            rows["b36_other_rate"].append(
                ((pred[b36] != b36_lab) & (pred[b36] != y[b36])).astype(np.float64)
            )
            rows["b36_prob_wrong"].append(pr[b36, y[b36]])
            rows["b36_prob_corrected"].append(pr[b36, b36_lab])
        for k in metrics:
            metrics[k][cell] = np.stack(rows[k])
    return metrics, sizes


# --------------------------------------------------------------------------------------- #
# ambiguity analysis (CIFAR-10H)
# --------------------------------------------------------------------------------------- #
def ambiguity_bins() -> dict:
    """Bin 0 = unanimous humans (entropy 0); bins 1..N = quartiles of the rest.

    Plain entropy quantiles would be degenerate: 4393 of the 10000 images have zero human
    entropy, so every quantile edge below the 44th percentile is 0. Splitting the unanimous
    images into their own bin keeps the remaining bins meaningful, and the realized edges and
    counts are reported.
    """
    h = load_cifar10h()["probs"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(h > 0, h * np.log(h), 0.0).sum(1)
    ent = np.clip(ent, 0.0, None)

    unanimous = ent <= 0.0
    rest = np.flatnonzero(~unanimous)
    qs = np.quantile(ent[rest], np.linspace(0, 1, N_AMBIGUITY_BINS + 1))
    qs[0], qs[-1] = -np.inf, np.inf

    bin_id = np.zeros(10000, dtype=np.int64)
    bin_id[rest] = 1 + np.clip(
        np.searchsorted(qs[1:-1], ent[rest], side="right"), 0, N_AMBIGUITY_BINS - 1
    )

    labels = ["H = 0 (unanimous)"]
    edges = np.quantile(ent[rest], np.linspace(0, 1, N_AMBIGUITY_BINS + 1))
    for i in range(N_AMBIGUITY_BINS):
        labels.append(f"Q{i+1}: {edges[i]:.3f}-{edges[i+1]:.3f}")

    return {
        "entropy": ent,
        "human_probs": h,
        "bin_id": bin_id,
        "labels": labels,
        "counts": [int((bin_id == k).sum()) for k in range(N_AMBIGUITY_BINS + 1)],
        "n_bins": N_AMBIGUITY_BINS + 1,
    }


def ambiguity_table(runs: dict, sl: dict, seeds: list[int], amb: dict) -> dict:
    """Per bin, per cell: accuracy and cross-entropy against the human soft labels."""
    y = sl["test_y"]
    corrected_full = sl["test_corrected_full"]
    keep = np.ones(10000, dtype=bool)
    keep[sl["test_ambiguous_idx"]] = False
    h = amb["human_probs"]
    out: dict[str, dict] = {}

    for cell, by_seed in runs.items():
        per_bin = []
        for k in range(amb["n_bins"]):
            m = amb["bin_id"] == k
            mi = np.flatnonzero(m)
            mk = np.flatnonzero(m & keep)
            accs, accs_c, ces = [], [], []
            for s in seeds:
                lg = by_seed[s]
                pred = lg.argmax(1)
                q = np.clip(softmax(lg), 1e-12, 1.0)
                accs.append(float((pred[mi] == y[mi]).mean()))
                accs_c.append(float((pred[mk] == corrected_full[mk]).mean()))
                ces.append(float(-(h[mi] * np.log(q[mi])).sum(1).mean()))
            per_bin.append({
                "bin": k,
                "label": amb["labels"][k],
                "n": int(m.sum()),
                "n_corrected_eligible": int(len(mk)),
                "mean_entropy": float(amb["entropy"][mi].mean()),
                "acc_vs_original_mean": float(np.mean(accs)),
                "acc_vs_original_std": float(np.std(accs, ddof=1)) if len(seeds) > 1 else 0.0,
                "acc_vs_corrected_mean": float(np.mean(accs_c)),
                "acc_vs_corrected_std": float(np.std(accs_c, ddof=1)) if len(seeds) > 1 else 0.0,
                "crossentropy_vs_human_mean": float(np.mean(ces)),
                "crossentropy_vs_human_std": float(np.std(ces, ddof=1)) if len(seeds) > 1 else 0.0,
            })
        out[f"{cell[0]}|{cell[1]}"] = per_bin
    return out


def slice_b_correlation(runs: dict, sl: dict, seeds: list[int], amb: dict) -> dict:
    """On slice (b): correlate the per-example original-wrong-label rate (over seeds) with the
    human probability mass CIFAR-10H puts on that same wrong label."""
    from scipy import stats

    y = sl["test_y"]
    b = sl["test_error_idx"]
    x = amb["human_probs"][b, y[b]]          # human mass on the original (wrong) label
    out: dict[str, dict] = {}
    for cell, by_seed in runs.items():
        rate = np.mean(
            [(by_seed[s].argmax(1)[b] == y[b]).astype(float) for s in seeds], axis=0
        )
        pear = stats.pearsonr(x, rate)
        spear = stats.spearmanr(x, rate)
        out[f"{cell[0]}|{cell[1]}"] = {
            "n": int(len(b)),
            "pearson_r": float(pear.statistic),
            "pearson_p": float(pear.pvalue),
            "spearman_rho": float(spear.statistic),
            "spearman_p": float(spear.pvalue),
            "mean_human_mass_on_wrong_label": float(x.mean()),
            "low_n": bool(len(b) < LOW_N),
        }
    out["_x_description"] = (
        "CIFAR-10H probability mass on the original (wrong) label, per slice-(b) example"
    )
    return out


# --------------------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------------------- #
def fig_main_wronglabel(stats_tbl: dict, pair: tuple[str, str], n_b: int, path: Path) -> None:
    viz.apply_style()
    import matplotlib.pyplot as plt

    small, large = pair
    x = np.arange(len(CONDS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    top = 0.0
    for i, m in enumerate((small, large)):
        mu = np.array([stats_tbl[(m, c)]["b_wrong_rate"]["mean"] for c in CONDS]) * 100
        lo = np.array([stats_tbl[(m, c)]["b_wrong_rate"]["ci"][0] for c in CONDS]) * 100
        hi = np.array([stats_tbl[(m, c)]["b_wrong_rate"]["ci"][1] for c in CONDS]) * 100
        off = (i - 0.5) * (w + 0.02)   # small surface gap between adjacent bars
        ax.bar(
            x + off, mu, width=w, color=viz.color_for(i),
            label=f"{m} ({'small' if i == 0 else 'large'})",
        )
        ax.errorbar(
            x + off, mu, yerr=[mu - lo, hi - mu], fmt="none",
            ecolor=viz.TEXT_SECONDARY, elinewidth=1.1, capsize=3,
        )
        top = max(top, hi.max())

    # headroom so the legend never sits on an error bar; exact values live in RESULTS.md
    # rather than as a number on every bar
    ax.set_ylim(0, top * 1.28)
    ax.set_xticks(x, [COND_LABEL[c].replace(" ", "\n", 1) for c in CONDS])
    ax.set_xlabel("training-set condition")
    ax.set_ylabel("predicts the original (wrong) label (%)")
    ax.set_title(
        "Original-wrong-label rate on slice (b), the mislabeled test examples",
        loc="left", pad=22,
    )
    ax.text(
        0.0, 1.012,
        f"slice (b) n={n_b}  ·  mean over 5 seeds  ·  "
        f"95% bootstrap CI, seeds and examples resampled jointly",
        transform=ax.transAxes, fontsize=8.5, color=viz.TEXT_SECONDARY, va="bottom",
    )
    ax.legend(loc="upper right", ncols=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def fig_acc_by_ambiguity(amb_tbl: dict, pair: tuple[str, str], amb: dict, path: Path) -> None:
    """Small multiples: one panel per condition, two series per panel."""
    viz.apply_style()
    import matplotlib.pyplot as plt

    small, large = pair
    fig, axes = plt.subplots(1, len(CONDS), figsize=(14.0, 4.1), sharey=True)
    xs = np.arange(amb["n_bins"])
    short = ["unanim."] + [f"Q{i+1}" for i in range(amb["n_bins"] - 1)]

    for ax, cond in zip(axes, CONDS):
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        for i, m in enumerate((small, large)):
            key = f"{m}|{cond}"
            if key not in amb_tbl:
                continue
            rows = amb_tbl[key]
            mu = np.array([r["acc_vs_original_mean"] for r in rows]) * 100
            sd = np.array([r["acc_vs_original_std"] for r in rows]) * 100
            ax.errorbar(
                xs, mu, yerr=sd, marker=viz.marker_for(i), capsize=2.5,
                color=viz.color_for(i), ecolor=viz.color_for(i), label=m,
            )
        ax.set_xticks(xs, short, fontsize=8.5)
        ax.set_title(COND_LABEL[cond], fontsize=10)
    axes[0].set_ylabel("accuracy vs original labels (%)")
    axes[0].legend(loc="lower left", fontsize=9)

    ns = ", ".join(f"{s} n={c}" for s, c in zip(short, amb["counts"]))
    fig.supxlabel("CIFAR-10H human-ambiguity bin", fontsize=10, y=0.02)
    fig.suptitle(
        "Accuracy by CIFAR-10H human-ambiguity bin, per training condition",
        x=0.006, y=0.975, ha="left", fontsize=11,
    )
    fig.text(
        0.006, 0.916,
        f"bin 0 = unanimous humans, Q1-Q4 = quartiles of the non-unanimous images "
        f"({ns})  ·  error bars = std over 5 seeds",
        fontsize=8.5, color=viz.TEXT_SECONDARY, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.905))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


# --------------------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------------------- #
METRIC_ORDER = [
    ("acc_original", "Accuracy, original labels", True),
    ("acc_corrected", "Accuracy, corrected labels", True),
    ("acc_slice_a", "Accuracy on slice (a), correctly labeled", True),
    ("b_wrong_rate", "slice (b): predicts ORIGINAL WRONG label", True),
    ("b_prob_wrong", "slice (b): mean softmax prob on the original wrong label", True),
    ("b36_wrong_rate", "slice (b, n=36 subset): predicts original wrong label", True),
    ("b36_corrected_rate", "slice (b, n=36 subset): predicts corrected label", True),
    ("b36_other_rate", "slice (b, n=36 subset): predicts something else", True),
    ("b36_prob_wrong", "slice (b, n=36): mean prob on original wrong label", True),
    ("b36_prob_corrected", "slice (b, n=36): mean prob on corrected label", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config()
    models = args.models or list(PAIRS["vgg"] + PAIRS["resnet"])
    sl = load_slices()
    runs = collect_logits(models)
    if not runs:
        raise SystemExit("no finished runs with test_logits.npy found under runs/")

    # Use only the seeds present in EVERY cell, so all cells are comparable.
    seed_sets = [set(v) for v in runs.values()]
    seeds = sorted(set.intersection(*seed_sets))
    if not seeds:
        raise SystemExit("no seed is present for every (model, condition) cell")
    dropped = {f"{k[0]}|{k[1]}": sorted(set(v) - set(seeds)) for k, v in runs.items()}
    dropped = {k: v for k, v in dropped.items() if v}

    present_pairs = [
        (nm, p) for nm, p in PAIRS.items()
        if all((m, c) in runs for m in p for c in CONDS)
    ]

    mats, sizes = build_matrices(runs, sl, seeds)
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    # point estimates and the bootstrap, metric by metric
    stats_tbl: dict = {}
    boot: dict[str, dict] = {}
    for key, _, _ in METRIC_ORDER:
        cells = mats[key]
        reps = bootstrap_cells(cells, args.bootstrap, rng)
        boot[key] = reps
        for cell, M in cells.items():
            per_seed = M.mean(1)
            lo, hi = ci(reps[cell])
            stats_tbl.setdefault(cell, {})[key] = {
                "mean": float(per_seed.mean()),
                "std": float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0,
                "per_seed": [float(v) for v in per_seed],
                "ci": [lo, hi],
                "n": sizes[key],
            }

    # ---- the pre-registered interaction statistic, and the other contrasts ----
    contrasts: dict = {}
    for nm, (small, large) in present_pairs:
        key = "b_wrong_rate"
        reps = boot[key]
        gap = {c: reps[(large, c)] - reps[(small, c)] for c in CONDS}
        gap_pt = {
            c: stats_tbl[(large, c)][key]["mean"] - stats_tbl[(small, c)][key]["mean"]
            for c in CONDS
        }
        entry = {
            "pair": [small, large],
            "metric": "original-wrong-label rate on slice (b)",
            "n_slice_b": sizes[key],
            "low_n": sizes[key] < LOW_N,
            "large_minus_small_per_condition": {
                c: {
                    "point": gap_pt[c],
                    "ci": list(ci(gap[c])),
                } for c in CONDS
            },
        }
        for name, (c1, c2) in {
            "interaction_C1_vs_C2": ("orig", "relabel"),
            "interaction_C3_vs_C4": ("remove_flagged", "remove_random"),
            "interaction_C1_vs_C4": ("orig", "remove_random"),
        }.items():
            inter = gap[c1] - gap[c2]
            entry[name] = {
                "definition": f"(Large - Small)_{COND_LABEL[c1]} - (Large - Small)_{COND_LABEL[c2]}",
                "point": gap_pt[c1] - gap_pt[c2],
                "ci": list(ci(inter)),
                "bootstrap_p_two_sided_vs_zero": float(
                    2 * min((inter <= 0).mean(), (inter >= 0).mean())
                ),
            }
        contrasts[nm] = entry

    # ---- CIFAR-10H ----
    amb = ambiguity_bins()
    amb_tbl = ambiguity_table(runs, sl, seeds, amb)
    corr = slice_b_correlation(runs, sl, seeds, amb)

    # ---- figures ----
    for nm, pair in present_pairs:
        suffix = "" if nm == "vgg" else f"_{nm}"
        fig_main_wronglabel(
            stats_tbl, pair, sizes["b_wrong_rate"],
            FIGURES / f"main_wronglabel_rate{suffix}.png",
        )
        fig_acc_by_ambiguity(
            amb_tbl, pair, amb, FIGURES / f"acc_by_ambiguity{suffix}.png"
        )

    payload = {
        "seeds_used": seeds,
        "seeds_dropped_for_balance": dropped,
        "n_bootstrap": args.bootstrap,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "epochs": cfg["epochs"],
        "cells": {f"{k[0]}|{k[1]}": v for k, v in stats_tbl.items()},
        "contrasts": contrasts,
        "ambiguity_bins": {
            "labels": amb["labels"], "counts": amb["counts"],
        },
        "ambiguity_table": amb_tbl,
        "slice_b_correlation_with_human_mass": corr,
    }
    with open(ARTIFACTS / "phase4_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    write_results_md(payload, stats_tbl, sizes, runs, seeds, amb, amb_tbl, corr, contrasts)
    print(f"wrote {REPO / 'RESULTS.md'}")


def write_results_md(
    payload, stats_tbl, sizes, runs, seeds, amb, amb_tbl, corr, contrasts
) -> None:
    import time

    L: list[str] = []
    A = L.append
    A("# RESULTS.md")
    A("")
    A("Numbers only. Interpretation is deliberately absent: the analysis and conclusions are")
    A("the students' to write (TASK.md, course rules).")
    A("")
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `python -m src.analyze`.")
    A("")
    A("## How to read these numbers")
    A("")
    A("Every cell is `mean ± std [95% CI] (n=slice size)` where:")
    A("")
    A("- **mean** and **std** are over the training seeds (std uses ddof=1).")
    A(f"- **95% CI** is a percentile bootstrap with {payload['n_bootstrap']} resamples in which")
    A("  seeds and test examples are resampled **jointly** -- one example resample and one")
    A("  seed resample per replicate, shared across all model x condition cells, so the CIs of")
    A("  differences and of the interaction statistic are computed within replicate.")
    A("- **n** is the number of test examples in the slice. Anything with n < "
      f"{LOW_N} is marked **low-n**.")
    A("")
    A(f"Seeds used: {seeds}. Epochs E = {payload['epochs']}.")
    if payload["seeds_dropped_for_balance"]:
        A("")
        A("Seeds present for some cells but dropped so every cell uses the same seed set: "
          f"`{payload['seeds_dropped_for_balance']}`")
    A("")
    A("### Slice definitions")
    A("")
    A("| slice | n | definition |")
    A("|---|---:|---|")
    A(f"| whole test set | 10000 | all CIFAR-10 test examples |")
    A(f"| (a) correctly labeled | {sizes['acc_slice_a']} | not human-confirmed as a label error |")
    A(f"| (b) mislabeled | {sizes['b_wrong_rate']} | human-confirmed label errors "
      "(<=2 of 5 MTurk workers chose the given label) |")
    A(f"| (b) n=36 subset | {sizes['b36_wrong_rate']} | the slice-(b) examples that have a single "
      "corrected label |")
    A(f"| corrected-label eligible | {sizes['acc_corrected']} | 10000 minus the 18 slice-(b) "
      "examples with no single corrected label |")
    A("")

    # ---------------- per cell ----------------
    A("## 1-3. Per model x condition")
    A("")
    cells = sorted(stats_tbl, key=lambda c: (c[0], CONDS.index(c[1])))
    for key, title, pct in METRIC_ORDER:
        n = sizes[key]
        A(f"### {title}  (n={n}{'  **low-n**' if n < LOW_N else ''})")
        A("")
        A("| model | condition | mean ± std [95% CI] | per-seed values |")
        A("|---|---|---|---|")
        for cell in cells:
            st = stats_tbl[cell][key]
            ps = ", ".join(f"{v*100:.2f}" for v in st["per_seed"])
            A(f"| {cell[0]} | {COND_LABEL[cell[1]]} | "
              f"{fmt(st['mean'], st['std'], st['ci'][0], st['ci'][1], st['n'], pct)} | {ps} |")
        A("")

    # ---------------- contrasts ----------------
    A("## 4. The pre-registered interaction statistic")
    A("")
    A("All of section 4 is the **original-wrong-label rate on slice (b)**, in percentage points.")
    A("")
    for nm, e in contrasts.items():
        small, large = e["pair"]
        flag = "  **low-n**" if e["low_n"] else ""
        A(f"### {small} (small) vs {large} (large)   (slice (b) n={e['n_slice_b']}{flag})")
        A("")
        A("`Large - Small` within each condition:")
        A("")
        A("| condition | Large - Small (pp) | 95% CI |")
        A("|---|---:|---|")
        for c in CONDS:
            g = e["large_minus_small_per_condition"][c]
            A(f"| {COND_LABEL[c]} | {g['point']*100:+.2f} | "
              f"[{g['ci'][0]*100:+.2f}, {g['ci'][1]*100:+.2f}] |")
        A("")
        A("Interaction statistics:")
        A("")
        A("| statistic | definition | point (pp) | 95% CI | bootstrap two-sided p vs 0 |")
        A("|---|---|---:|---|---:|")
        for name in ("interaction_C1_vs_C2", "interaction_C3_vs_C4", "interaction_C1_vs_C4"):
            d = e[name]
            A(f"| `{name}` | {d['definition']} | {d['point']*100:+.2f} | "
              f"[{d['ci'][0]*100:+.2f}, {d['ci'][1]*100:+.2f}] | "
              f"{d['bootstrap_p_two_sided_vs_zero']:.4f} |")
        A("")
        A("`interaction_C1_vs_C2` is the pre-registered key statistic from TASK.md.")
        A("")

    # ---------------- ambiguity ----------------
    A("## 5. CIFAR-10H ambiguity analysis")
    A("")
    A("Human entropy is computed from `cifar10h-probs.npy` in nats. Plain entropy quantiles")
    A("would be degenerate -- 4393 of the 10000 test images have zero human entropy, so every")
    A("quantile edge below the 44th percentile is 0 -- so bin 0 holds the unanimous images and")
    A("bins Q1-Q4 are quartiles of the remaining non-unanimous images.")
    A("")
    A("| bin | definition (entropy, nats) | n |")
    A("|---|---|---:|")
    for i, (lab, c) in enumerate(zip(amb["labels"], amb["counts"])):
        A(f"| {i} | {lab} | {c} |")
    A("")
    A("### Accuracy and cross-entropy against the human soft labels, per bin")
    A("")
    A("Cross-entropy is `-sum_c h[i,c] log q[i,c]` with `h` the CIFAR-10H soft label and `q`")
    A("the model softmax; lower is closer to the human distribution.")
    A("")
    A("| model | condition | bin | n | mean H | acc vs original | acc vs corrected | CE vs human |")
    A("|---|---|---|---:|---:|---|---|---|")
    for key in sorted(amb_tbl):
        model, cond = key.split("|")
        for r in amb_tbl[key]:
            lowf = "  **low-n**" if r["n"] < LOW_N else ""
            A(f"| {model} | {COND_LABEL[cond]} | {r['label']} | {r['n']}{lowf} | "
              f"{r['mean_entropy']:.3f} | "
              f"{r['acc_vs_original_mean']*100:.2f}% ± {r['acc_vs_original_std']*100:.2f} | "
              f"{r['acc_vs_corrected_mean']*100:.2f}% ± {r['acc_vs_corrected_std']*100:.2f} | "
              f"{r['crossentropy_vs_human_mean']:.4f} ± {r['crossentropy_vs_human_std']:.4f} |")
    A("")
    A("### Slice (b): original-wrong-label rate vs human mass on that wrong label")
    A("")
    A("For each slice-(b) example, `x` = CIFAR-10H probability mass on the original (wrong)")
    A("label and `y` = the fraction of seeds whose argmax is that original wrong label.")
    A("")
    nb = sizes["b_wrong_rate"]
    A(f"All correlations below have n={nb}{'  **low-n**' if nb < LOW_N else ''}.")
    A("")
    A("| model | condition | n | Pearson r | p | Spearman rho | p |")
    A("|---|---|---:|---:|---:|---:|---:|")
    for key in sorted(k for k in corr if not k.startswith("_")):
        model, cond = key.split("|")
        c = corr[key]
        A(f"| {model} | {COND_LABEL[cond]} | {c['n']} | {c['pearson_r']:+.4f} | "
          f"{c['pearson_p']:.4f} | {c['spearman_rho']:+.4f} | {c['spearman_p']:.4f} |")
    A("")
    A("## 6. Figures")
    A("")
    A("- `figures/main_wronglabel_rate.png` -- original-wrong-label rate on slice (b), "
      "x = condition, bars small vs large, error bars 95% bootstrap CI.")
    A("- `figures/acc_by_ambiguity.png` -- accuracy by CIFAR-10H ambiguity bin, one panel "
      "per condition.")
    A("- `figures/phase1_prevalence.png` -- Phase 1 accuracy vs label-error prevalence.")
    A("")
    A("Machine-readable copy of everything above: `artifacts/phase4_results.json`.")
    A("")

    with open(REPO / "RESULTS.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
