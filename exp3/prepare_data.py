"""Rebuild the Exp 3 test data from the project root with python exp3/prepare_data.py.
Needs torchvision and numpy. Existing team artifacts are optional, read-only cross-checks.
"""
from pathlib import Path
import csv
import hashlib
import json
from urllib.request import urlopen

import numpy as np
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "external/exp3/data"
REV = "6d5d6b31a13216290afc40e5c6319399c4d15c06"
BASE = f"https://raw.githubusercontent.com/cleanlab/label-errors/{REV}/"


def source(rel, sha):
    path = OUT / Path(rel).name
    if not path.exists():
        with urlopen(BASE + rel, timeout=45) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError(f"Unexpected download for {rel}")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected local copy of {rel}")
    return path


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    votes = source("mturk/cifar10_mturk.json",
                   "81b2c16c9eee060d6cc2390f6bbce1e0e7be0a050574be5177c9428f3596b5b5")
    original = source("original_test_labels/cifar10_test_set_original_labels.npy",
                      "8fba587d5b11011df52b2a20eb4a272eeaf20c2d162554059f714d4b78d23aed")
    rows = sorted(json.loads(votes.read_text()), key=lambda row: row["id"])
    ds = CIFAR10(root=str(ROOT / "external/cifar10"), train=False, download=True)
    images = np.ascontiguousarray(ds.data)
    y = np.asarray(ds.targets, dtype=np.int64)
    np.testing.assert_array_equal(y, np.load(original, allow_pickle=False))
    if images.shape != (10000, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected test image format")
    ids = np.array([r["id"] for r in rows])
    if len(rows) != 275 or len(set(ids)) != 275 or ids.min() < 0 or ids.max() >= len(y):
        raise ValueError("Bad MTurk IDs")
    paper, team, errors = {}, {}, []
    audit = []
    for r in rows:
        i, old, alt, v = r["id"], r["given_original_label"], r["our_guessed_label"], r["mturk"]
        if old != y[i] or sum(v.values()) != 5 or not (0 <= alt < 10) or old == alt:
            raise ValueError(f"Unexpected label or votes for test image {i}")
        if v["given"] >= 3:
            continue
        errors.append(i)
        # Paper Table S2 uses three or more votes for the alternative.
        if v["guessed"] >= 3:
            paper[i] = alt
        # Team src/data.py compares the three non-original vote categories.
        if v["guessed"] > max(v["both"], v["neither"]):
            team[i] = alt
        audit.append([i, ds.classes[old], ds.classes[alt], v["given"], v["guessed"],
                      v["both"], v["neither"], ds.classes[alt] if i in paper else "",
                      ds.classes[alt] if i in team else ""])
    if (len(paper), len(team), len(errors)) != (18, 36, 54) or not paper.items() <= team.items():
        raise ValueError("Unexpected label subsets")
    arrays = dict(test_images=images, original_labels=y, classes=np.array(ds.classes),
                  paper18_idx=np.array(list(paper)), paper18_labels=np.array(list(paper.values())),
                  team36_idx=np.array(list(team)), team36_labels=np.array(list(team.values())),
                  error54_idx=np.array(errors))
    checks = {"test_mturk_flagged_idx": ids, "test_error_idx": arrays["error54_idx"],
              "test_corrected_idx": arrays["team36_idx"],
              "test_corrected_labels_at_idx": arrays["team36_labels"],
              "test_ambiguous_idx": np.setdiff1d(errors, list(team)),
              "test_correct_idx": np.setdiff1d(np.arange(len(y)), errors)}
    for name, expected in checks.items():
        path = ROOT / "artifacts" / (name + ".npy")
        if path.exists():
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), expected)
            print("Matched", name)
    np.savez_compressed(OUT / "cifar10_exp3.npz", **arrays)
    with (OUT / "votes54.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_index", "original", "suggestion", "votes_original", "votes_suggestion",
                    "votes_both", "votes_neither", "paper18_label", "team36_label"])
        w.writerows(audit)
    print("Validated all 10,000 test labels and 275 vote records.")
    print("Paper 18, team 36, errors 54. Output:", OUT)


if __name__ == "__main__":
    main()
