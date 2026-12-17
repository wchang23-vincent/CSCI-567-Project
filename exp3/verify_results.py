"""Recompute the public VGG scores offline with NumPy and verify the saved tables."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
# SHA-256 of the published CIFAR-10 original labels encoded as one byte per class.
LABEL_HASH = "cec8a24a1e92aa2ecaa0bbd3dbfa86bf6cd8759fbd209a832824c8cf0afca9d5"


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    # Reverse the team's 36 edits using the original labels in the vote records.
    original = np.load(HERE.parent / "artifacts/test_corrected_full.npy", allow_pickle=False)
    groups = {"full": np.arange(10000), "error54": [], "paper18": [], "team36": []}
    saved = read_rows(OUT / "predictions.csv")
    votes = read_rows(HERE / "inputs/votes54.csv")
    if len(saved) != 54 or len(votes) != 54:
        raise ValueError("Expected 54 vote rows and 54 predictions.")
    for v, p in zip(votes, saved):
        i = int(v["test_index"])
        original[i] = CLASSES.index(v["original"])
        groups["error54"].append(i)
        alt = int(v["votes_suggestion"])
        rules = {"paper18": alt >= 3, "team36": alt > max(int(v["votes_both"]), int(v["votes_neither"]))}
        if p["test_index"] != str(i) or p["original"] != v["original"]:
            raise ValueError(f"Index or label mismatch at {i}")
        for group, accepted in rules.items():
            if p[group + "_label"] != (v["suggestion"] if accepted else ""):
                raise ValueError(f"Unexpected {group} correction at {i}")
            if accepted:
                groups[group].append(i)
    if hashlib.sha256(original.astype("uint8").tobytes()).hexdigest() != LABEL_HASH:
        raise ValueError("Reconstructed labels differ from the original test labels.")
    if [len(set(groups[k])) for k in ("error54", "paper18", "team36")] != [54, 18, 36]:
        raise ValueError("Unexpected subset sizes.")
    corrected = {int(v["test_index"]): CLASSES.index(v["suggestion"]) for v in votes}
    metrics = json.loads((OUT / "metrics.json").read_text())["scores"]
    table = read_rows(OUT / "comparison.csv")
    for model in ("vgg11_bn", "vgg19_bn"):
        logits = np.load(OUT / f"{model}_logits.npy", allow_pickle=False)
        if logits.shape != (10000, 10) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid logits for {model}")
        pred = logits.argmax(axis=1)
        if [CLASSES[pred[i]] for i in groups["error54"]] != [p[model] for p in saved]:
            raise ValueError(f"Prediction mismatch for {model}")
        for group, idx in groups.items():
            row, = [r for r in table if r["model"] == model and r["subset"] == group]
            score = metrics[model][group]
            counts = {"original": int((pred[idx] == original[idx]).sum())}
            if group in ("paper18", "team36"):
                counts["corrected"] = sum(int(pred[i] == corrected[i]) for i in idx)
            np.testing.assert_equal([int(row["n"]), score["n"]], [len(idx)] * 2)
            for key, count in counts.items():
                pct = 100 * count / len(idx)
                np.testing.assert_equal([int(row[key + "_hits"]), score[key + "_hits"]], [count] * 2)
                np.testing.assert_allclose(score[key + "_pct"], pct)
                np.testing.assert_allclose(float(row[key + "_pct"]), pct, atol=0.005, rtol=0)
            print(model, group, len(idx), counts)


if __name__ == "__main__":
    main()
