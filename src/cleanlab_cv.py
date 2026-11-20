"""Phase 2 step 1: 5-fold stratified CV on the CIFAR-10 training set with ResNet-18.

Produces out-of-sample predicted probabilities for all 50000 training examples, which is what
confident learning needs. Same recipe and same E as every other run; seed 0.

Usage:
    python -m src.cleanlab_cv
    python -m src.cleanlab_cv --epochs 2        # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ARTIFACTS, GpuCifar, load_cifar10_numpy  # noqa: E402
from src.train import fit_model, load_config, train_subset_logits  # noqa: E402


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z, dtype=np.float64)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to run on CPU")

    cfg = load_config()
    cl = cfg["cleanlab"]
    epochs = int(args.epochs or cfg["epochs"])
    model_name = cl["cv_model"]
    n_folds = int(cl["n_folds"])
    cv_seed = int(cl["cv_seed"])
    eval_bs = int(cfg["eval_batch_size"])

    raw = load_cifar10_numpy()
    y = raw["train_y"]
    gd = GpuCifar(
        raw["train_x"], y, raw["test_x"], raw["test_y"], torch.device("cuda")
    )
    gd.set_train_labels(y)  # CV always uses the ORIGINAL training labels

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    pred_probs = np.zeros((len(y), 10), dtype=np.float32)
    filled = np.zeros(len(y), dtype=bool)
    fold_info = []
    t0 = time.time()

    for fold, (tr, ho) in enumerate(skf.split(np.zeros(len(y)), y)):
        print(f"=== fold {fold}: train {len(tr)} / held-out {len(ho)} ===", flush=True)
        model, rows, secs = fit_model(
            model_name, tr, cfg, gd, seed=cv_seed, epochs=epochs,
            tag=f"cv/{model_name}/fold{fold}",
        )
        logits = train_subset_logits(model, gd, ho, eval_bs)
        pred_probs[ho] = softmax_np(logits)
        filled[ho] = True
        acc = float((logits.argmax(1) == y[ho]).mean())
        fold_info.append({
            "fold": fold,
            "n_train": int(len(tr)),
            "n_heldout": int(len(ho)),
            "heldout_acc": acc,
            "final_train_acc_augmented": rows[-1]["train_acc"],
            "mean_epoch_seconds": round(float(np.mean(secs)), 3),
        })
        print(f"fold {fold} held-out acc {acc:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    assert filled.all(), "every training example must receive an out-of-sample prediction"
    assert np.allclose(pred_probs.sum(1), 1.0, atol=1e-4)

    out = args.out or (ARTIFACTS / "train_pred_probs.npy")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred_probs)

    summary = {
        "model": model_name,
        "n_folds": n_folds,
        "cv_seed": cv_seed,
        "epochs": epochs,
        "folds": fold_info,
        "mean_heldout_acc": float(np.mean([f["heldout_acc"] for f in fold_info])),
        "overall_oos_acc": float((pred_probs.argmax(1) == y).mean()),
        "wall_seconds": round(time.time() - t0, 1),
        "pred_probs_path": str(out.relative_to(ARTIFACTS.parent)),
    }
    with open(ARTIFACTS / "train_pred_probs_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
