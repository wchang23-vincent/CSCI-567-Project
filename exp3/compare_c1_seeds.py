"""Compare five paired Exp 1 C1 runs with the two Fig. 3c reference pairs."""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = ("vgg11", "vgg19")
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()


def read_csv(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def predictions(model, seed, indices):
    folder = HERE.parent / "runs" / f"{model}_orig_seed{seed}"
    info = json.loads((folder / "config.json").read_text())["metrics"]
    if not (folder / "done.flag").exists() or (
        info["model"], info["cond"], info["seed"], info["epochs"]
    ) != (model, "orig", seed, 100):
        raise ValueError(f"Expected completed C1 run: {folder}")
    logits = np.load(folder / "test_logits.npy", allow_pickle=False)
    if logits.shape != (10000, 10) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid test logits: {folder}")
    return np.array(CLASSES)[logits[indices].argmax(axis=1)]


def winner(a, b):
    return "vgg11" if a > b else "vgg19" if b > a else "tie"


def main():
    # Reuse the exact image IDs and labels exported by the public-checkpoint run.
    images = [r for r in read_csv("predictions.csv") if r["paper18_label"]]
    idx = np.array([int(r["test_index"]) for r in images])
    if len(idx) != 18 or len(set(idx)) != 18 or not np.all((0 <= idx) & (idx < 10000)):
        raise ValueError("Expected the 18 unique Fig. 3c test indices.")
    labels = np.array([[r[k] for r in images] for k in ("original", "paper18_label")])
    if not np.isin(labels, CLASSES).all() or np.any(labels[0] == labels[1]):
        raise ValueError("Invalid original or corrected labels.")

    refs = {r["model"]: r for r in read_csv("comparison.csv") if r["subset"] == "paper18"}
    rows = []
    for name, prefix in [("Table S2", "paper_"), ("Public", "")]:
        values = [float(refs[m + "_bn"][prefix + key + "_pct"])
                  for key in ("original", "corrected") for m in MODELS]
        rows.append((name, values))

    scores = []
    for seed in range(5):
        preds = []
        for model in MODELS:
            pred = predictions(model, seed, idx)
            preds.append(pred)
            for row, value in zip(images, pred):
                row[f"{model}_seed{seed}"] = value
        # Each column is scored twice with identical predictions and different labels.
        hits = (labels[:, None, :] == np.array(preds)[None, :, :]).sum(axis=2)
        scores.append(hits.flatten() * 100 / len(idx))
        rows.append((f"C1 seed {seed}", scores[-1]))
    rows.append(("C1 mean", np.mean(scores, axis=0)))
    rows.append(("C1 sample SD", np.std(scores, axis=0, ddof=1)))

    with (RESULTS / "paper18_seeds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "original_vgg11_pct", "original_vgg19_pct",
                         "corrected_vgg11_pct", "corrected_vgg19_pct",
                         "original_leader", "corrected_leader", "paper_direction_reversal"])
        for source, values in rows:
            old, new = winner(*values[:2]), winner(*values[2:])
            ranks = [old, new, old == "vgg19" and new == "vgg11"]
            writer.writerow([source, *(f"{x:.2f}" for x in values),
                             *(["", "", ""] if source == "C1 sample SD" else ranks)])
    with (RESULTS / "paper18_predictions.csv").open("w", newline="") as f:
        fields = [key for key in images[0] if key != "team36_label"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(images)
    print((RESULTS / "paper18_seeds.csv").read_text())


if __name__ == "__main__":
    main()
