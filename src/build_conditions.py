"""Phase 2 steps 2-5: run confident learning, build the four training conditions, report.

Usage:
    python -m src.build_conditions
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ARTIFACTS, CLASSES, REPO, load_cifar10_numpy  # noqa: E402
from src.train import load_config  # noqa: E402

GRID_SEED = 7           # fixed seed for the human-inspection image grids
N_GRID_EXAMPLES = 100
GRID_SIDE = 5           # 5x5 = 25 per figure, 4 figures


def build() -> dict:
    cfg = load_config()
    raw = load_cifar10_numpy()
    y = raw["train_y"].astype(np.int64)
    n = len(y)

    pp_path = ARTIFACTS / "train_pred_probs.npy"
    if not pp_path.exists():
        raise FileNotFoundError(f"{pp_path} missing - run src/cleanlab_cv.py first")
    pred_probs = np.load(pp_path).astype(np.float64)
    assert pred_probs.shape == (n, 10), pred_probs.shape

    from cleanlab.filter import find_label_issues

    # defaults, as TASK.md specifies
    issues = find_label_issues(labels=y, pred_probs=pred_probs)
    flagged = np.flatnonzero(issues).astype(np.int64)
    suggested_full = pred_probs.argmax(1).astype(np.int64)
    suggested = suggested_full[flagged]

    np.save(ARTIFACTS / "flagged_idx.npy", flagged)
    np.save(ARTIFACTS / "suggested_labels.npy", suggested)
    np.save(ARTIFACTS / "suggested_labels_full.npy", suggested_full)

    n_flagged = int(len(flagged))
    # cleanlab can flag an example whose argmax still equals the given label; relabeling such
    # an example is a no-op, so report how many there are.
    n_noop = int((suggested == y[flagged]).sum())

    # ---------------- the four conditions ----------------
    all_idx = np.arange(n, dtype=np.int64)
    cond: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    cond["orig"] = (all_idx, y.copy())

    relabel_y = y.copy()
    relabel_y[flagged] = suggested
    cond["relabel"] = (all_idx, relabel_y)

    keep_rf = np.setdiff1d(all_idx, flagged, assume_unique=True)
    cond["remove_flagged"] = (keep_rf, y[keep_rf])

    non_flagged = np.setdiff1d(all_idx, flagged, assume_unique=True)
    rng = np.random.default_rng(int(cfg["cleanlab"]["remove_random_seed"]))
    drop_random = np.sort(rng.choice(non_flagged, size=n_flagged, replace=False))
    keep_rr = np.setdiff1d(all_idx, drop_random, assume_unique=True)
    cond["remove_random"] = (keep_rr, y[keep_rr])

    np.save(ARTIFACTS / "removed_random_idx.npy", drop_random)

    cdir = ARTIFACTS / "conditions"
    cdir.mkdir(parents=True, exist_ok=True)
    for name, (idx, lab) in cond.items():
        assert idx.shape == lab.shape
        np.save(cdir / f"{name}_idx.npy", idx)
        np.save(cdir / f"{name}_labels.npy", lab)

    # invariants the design depends on
    assert len(cond["remove_flagged"][0]) == len(cond["remove_random"][0]) == n - n_flagged
    assert len(cond["orig"][0]) == len(cond["relabel"][0]) == n
    assert np.intersect1d(drop_random, flagged).size == 0, "C4 must drop only non-flagged"
    assert (cond["orig"][1] == raw["train_y"]).all()

    # ---------------- reporting ----------------
    per_class_given = {CLASSES[c]: int((y[flagged] == c).sum()) for c in range(10)}
    per_class_total = {CLASSES[c]: int((y == c).sum()) for c in range(10)}
    per_class_rate = {
        CLASSES[c]: per_class_given[CLASSES[c]] / per_class_total[CLASSES[c]]
        for c in range(10)
    }
    per_class_suggested = {CLASSES[c]: int((suggested == c).sum()) for c in range(10)}

    conf = np.zeros((10, 10), dtype=np.int64)   # rows: given, cols: suggested
    np.add.at(conf, (y[flagged], suggested), 1)
    np.save(ARTIFACTS / "flagged_confusion_given_to_suggested.npy", conf)

    summary = {
        "n_train": n,
        "n_flagged": n_flagged,
        "flagged_fraction": n_flagged / n,
        "n_flagged_where_suggestion_equals_given_label": n_noop,
        "cleanlab_call": "cleanlab.filter.find_label_issues(labels, pred_probs)  # defaults",
        "cleanlab_version": __import__("cleanlab").__version__,
        "suggested_label_rule": "argmax of out-of-sample pred_probs",
        "remove_random_seed": int(cfg["cleanlab"]["remove_random_seed"]),
        "condition_sizes": {k: int(len(v[0])) for k, v in cond.items()},
        "per_class_flagged_counts_by_given_label": per_class_given,
        "per_class_train_totals": per_class_total,
        "per_class_flagged_rate": per_class_rate,
        "per_class_flagged_counts_by_suggested_label": per_class_suggested,
        "confusion_given_to_suggested_rows_given_cols_suggested": conf.tolist(),
        "classes": list(CLASSES),
    }
    with open(ARTIFACTS / "flagged_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_grids(raw["train_x"], y, flagged, suggested)
    return summary


def make_grids(
    train_x: np.ndarray, y: np.ndarray, flagged: np.ndarray, suggested: np.ndarray
) -> None:
    """Save image grids of randomly chosen flagged examples for the humans to inspect.

    Deliberately no judgement of my own about these images -- just given vs suggested labels.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(GRID_SEED)
    k = min(N_GRID_EXAMPLES, len(flagged))
    pick = rng.choice(len(flagged), size=k, replace=False)
    per = GRID_SIDE * GRID_SIDE

    chosen_log = []
    for g0 in range(0, k, per):
        sel = pick[g0 : g0 + per]
        # Generous vertical room per row: each caption is three lines and must not crowd the
        # image above it -- these sheets exist to be read by hand.
        fig, axes = plt.subplots(
            GRID_SIDE, GRID_SIDE, figsize=(2.1 * GRID_SIDE, 2.95 * GRID_SIDE)
        )
        fig.subplots_adjust(hspace=0.55)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, j in zip(axes.ravel(), sel):
            ti = int(flagged[j])
            ax.imshow(train_x[ti])
            ax.set_title(
                f"train idx {ti}\ngiven: {CLASSES[y[ti]]}\n"
                f"cleanlab: {CLASSES[int(suggested[j])]}",
                fontsize=8,
            )
            chosen_log.append(
                {
                    "train_idx": ti,
                    "given": CLASSES[y[ti]],
                    "cleanlab_suggested": CLASSES[int(suggested[j])],
                }
            )
        num = g0 // per + 1
        fig.suptitle(
            f"cleanlab-flagged CIFAR-10 training examples "
            f"(random sample, seed {GRID_SEED}) - sheet {num}",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = ARTIFACTS / f"flagged_grid_{num:02d}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"wrote {path}")

    with open(ARTIFACTS / "flagged_grid_contents.json", "w", encoding="utf-8") as f:
        json.dump(chosen_log, f, indent=2)


def main() -> None:
    s = build()
    print(json.dumps({k: v for k, v in s.items() if k != "confusion_given_to_suggested_rows_given_cols_suggested"}, indent=2))
    conf = np.array(s["confusion_given_to_suggested_rows_given_cols_suggested"])
    print("\nconfusion matrix of flagged examples (rows = given, cols = cleanlab suggestion)")
    print("given\\sugg  " + " ".join(f"{c[:5]:>5}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c:>10}  " + " ".join(f"{v:>5d}" for v in conf[i]))


if __name__ == "__main__":
    main()
