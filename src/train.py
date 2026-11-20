"""Training for one (model, condition, seed) run.

The recipe is fixed for ALL runs by configs/default.yaml and is never tuned per model or per
condition (TASK.md). This module only reads the config; it does not contain any per-model
special case.

Usage:
    python -m src.train --model vgg11 --cond orig --seed 0
    python -m src.train --model vgg11 --cond orig --seed 0 --epochs 2 --timing-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ARTIFACTS, GpuCifar, REPO, load_cifar10_numpy  # noqa: E402
from src.models import build_model  # noqa: E402

CONDITIONS = ("orig", "relabel", "remove_flagged", "remove_random")


# --------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------- #
def load_config(path: Path | None = None) -> dict:
    path = path or (REPO / "configs" / "default.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def nvidia_driver_version() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip().splitlines()[0].strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"unavailable ({exc})"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO),
            capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip() or "unavailable"
    except Exception:  # pragma: no cover
        return "unavailable"


def environment_record() -> dict:
    import torchvision
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_total_mem_bytes": torch.cuda.get_device_properties(0).total_memory,
        "nvidia_driver": nvidia_driver_version(),
        "cuda_version_torch_built_with": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "git_commit": git_commit(),
    }


def lr_at(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    """Linear warmup over the first `warmup_steps`, then cosine decay to 0."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def condition_paths(cond: str) -> tuple[Path, Path]:
    d = ARTIFACTS / "conditions"
    return d / f"{cond}_idx.npy", d / f"{cond}_labels.npy"


def load_condition(cond: str, train_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (train indices into the 50k set, labels aligned with those indices).

    C1 `orig` is defined without reference to cleanlab -- it is simply the full training set
    with its original labels -- so it is constructed here rather than read from disk. That lets
    Phase 1 run before Phase 2 exists. build_conditions.py still writes orig_idx/orig_labels
    and asserts they agree with this construction.
    """
    if cond == "orig":
        return np.arange(len(train_y), dtype=np.int64), train_y.astype(np.int64).copy()
    ip, lp = condition_paths(cond)
    if not ip.exists():
        raise FileNotFoundError(
            f"{ip} missing - run Phase 2 (src/build_conditions.py) first"
        )
    idx = np.load(ip).astype(np.int64)
    lab = np.load(lp).astype(np.int64)
    assert idx.shape == lab.shape, (idx.shape, lab.shape)
    return idx, lab


# --------------------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------------------- #
@torch.no_grad()
def test_logits(model: nn.Module, gd: GpuCifar, batch_size: int) -> np.ndarray:
    """Final-epoch test logits, (10000, 10) float32.

    Evaluated in full fp32 (no autocast) so the saved logits -- and therefore the softmax
    probabilities Phase 4 needs -- are not quantized to bf16's ~3 significant digits. This
    affects evaluation only, never training.
    """
    model.eval()
    out = []
    for xb, _ in gd.test_batches(batch_size):
        out.append(model(xb).float().cpu())
    logits = torch.cat(out).numpy().astype(np.float32)
    assert logits.shape == (gd.n_test, 10), logits.shape
    return logits


@torch.no_grad()
def train_subset_logits(
    model: nn.Module, gd: GpuCifar, idx: np.ndarray, batch_size: int
) -> np.ndarray:
    """fp32 logits on un-augmented training images at `idx` (order preserved)."""
    model.eval()
    t_idx = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(gd.device)
    out = []
    for xb, _ in gd.eval_batches_from_train(t_idx, batch_size):
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def train_subset_predictions(
    model: nn.Module, gd: GpuCifar, idx: np.ndarray, batch_size: int
) -> np.ndarray:
    """argmax predictions on un-augmented training images at `idx` (order preserved)."""
    return train_subset_logits(model, gd, idx, batch_size).argmax(1)


# --------------------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------------------- #
def fit_model(
    model_name: str,
    tr_idx: np.ndarray,
    cfg: dict,
    gd: GpuCifar,
    seed: int,
    epochs: int,
    csv_path: Path | None = None,
    tag: str = "",
) -> tuple[nn.Module, list[dict], list[float]]:
    """Train one model with the fixed recipe. `gd.train_y` must already hold the labels.

    Shared by Phase 3 runs and the Phase 2 cross-validation so that both use exactly the same
    recipe with no chance of drift.
    """
    device = gd.device
    batch_size = int(cfg["batch_size"])
    n_train = len(tr_idx)

    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(model_name).to(device).to(memory_format=torch.channels_last)

    opt = torch.optim.SGD(
        model.parameters(),
        lr=cfg["peak_lr"],
        momentum=cfg["momentum"],
        nesterov=bool(cfg["nesterov"]),
        weight_decay=cfg["weight_decay"],
    )
    # label_smoothing is 0 on purpose: smoothing would change the quantity we measure.
    crit = nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))

    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(round(cfg["warmup_frac"] * total_steps))

    # Seed k controls init (above) and data order + augmentation (this generator).
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1_000_003 + 17)

    t_tr_idx = torch.from_numpy(np.asarray(tr_idx, dtype=np.int64)).to(device)
    rows: list[dict] = []
    epoch_secs: list[float] = []
    step = 0
    lr = 0.0

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n_train, device=device, generator=gen)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        for s in range(0, n_train, batch_size):
            bidx = t_tr_idx[perm[s : s + batch_size]]
            xb, yb = gd.train_batch(bidx, gen)

            lr = lr_at(step, total_steps, warmup_steps, cfg["peak_lr"])
            for g in opt.param_groups:
                g["lr"] = lr

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = yb.numel()
            loss_sum += loss.detach() * bs
            correct += (logits.detach().argmax(1) == yb).sum()
            seen += bs
            step += 1

        torch.cuda.synchronize()
        dt = time.time() - t0
        epoch_secs.append(dt)
        row = {
            "epoch": epoch,
            "lr_end_of_epoch": lr,
            "train_loss": float(loss_sum.item() / seen),
            "train_acc": float(correct.item() / seen),
            "epoch_seconds": round(dt, 3),
        }
        rows.append(row)
        print(
            f"[{tag or model_name}] epoch {epoch+1}/{epochs} "
            f"loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} ({dt:.1f}s)",
            flush=True,
        )
        if csv_path is not None:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    return model, rows, epoch_secs


def train_run(
    model_name: str,
    cond: str,
    seed: int,
    cfg: dict,
    out_dir: Path,
    gd: GpuCifar,
    raw: dict,
    epochs_override: int | None = None,
    timing_only: bool = False,
) -> dict:
    epochs = int(epochs_override or cfg["epochs"])
    eval_bs = int(cfg["eval_batch_size"])

    tr_idx, tr_lab = load_condition(cond, raw["train_y"])
    n_train = len(tr_idx)

    # Labels for the training subset are written into a full-length vector, so GpuCifar can be
    # indexed by the original 50k index throughout.
    full_labels = raw["train_y"].copy()
    full_labels[tr_idx] = tr_lab
    gd.set_train_labels(full_labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    model, rows, epoch_secs = fit_model(
        model_name, tr_idx, cfg, gd, seed, epochs,
        csv_path=out_dir / "train_log.csv",
        tag=f"{model_name}/{cond}/s{seed}",
    )
    wall = time.time() - t_start
    n_params = sum(p.numel() for p in model.parameters())

    metrics: dict = {
        "model": model_name,
        "cond": cond,
        "seed": seed,
        "epochs": epochs,
        "n_train": int(n_train),
        "n_params": int(n_params),
        "wall_seconds": round(wall, 2),
        "mean_epoch_seconds": round(float(np.mean(epoch_secs)), 3),
        "median_epoch_seconds": round(float(np.median(epoch_secs)), 3),
        "final_train_loss": rows[-1]["train_loss"],
        "final_train_acc_augmented": rows[-1]["train_acc"],
        "peak_gpu_mem_bytes": int(torch.cuda.max_memory_allocated()),
    }

    if timing_only:
        return metrics

    # ---- final-epoch evaluation only; the test set never informs any decision ----
    logits = test_logits(model, gd, eval_bs)
    np.save(out_dir / "test_logits.npy", logits)
    metrics["test_acc_original_labels"] = float((logits.argmax(1) == raw["test_y"]).mean())

    # One un-augmented pass over the WHOLE training set. Saving these predictions means every
    # train-side metric can be recomputed later without retraining -- the same reason TASK.md
    # gives for saving test logits, including metrics not anticipated now, such as accuracy on
    # the examples C3/C4 removed and this run therefore never saw. See DEVIATIONS.md item 9.
    all_train = np.arange(gd.n_train, dtype=np.int64)
    train_pred = train_subset_predictions(model, gd, all_train, eval_bs)
    np.save(out_dir / "train_preds.npy", train_pred.astype(np.int8))

    # train accuracy against this run's own training labels
    metrics["train_acc_own_labels_clean"] = float((train_pred[tr_idx] == tr_lab).mean())

    # accuracy on the flagged *training* examples, against both candidate labels
    fl_path = ARTIFACTS / "flagged_idx.npy"
    if fl_path.exists():
        fl = np.load(fl_path).astype(np.int64)
        sug = np.load(ARTIFACTS / "suggested_labels.npy").astype(np.int64)
        fp = train_pred[fl]
        metrics["n_flagged_train"] = int(len(fl))
        metrics["flagged_train_acc_vs_original"] = float(
            (fp == raw["train_y"][fl]).mean()
        )
        metrics["flagged_train_acc_vs_cleanlab_suggestion"] = float((fp == sug).mean())
        # how many flagged examples this run actually trained on (0 by construction for C3)
        metrics["n_flagged_in_training_set"] = int(np.isin(fl, tr_idx).sum())

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to run on CPU")

    cfg = load_config(args.config)
    out_dir = args.out or (REPO / "runs" / f"{args.model}_{args.cond}_seed{args.seed}")
    done = out_dir / "done.flag"
    if done.exists():
        print(f"SKIP {out_dir.name}: done.flag present")
        return

    raw = load_cifar10_numpy()
    gd = GpuCifar(
        raw["train_x"], raw["train_y"], raw["test_x"], raw["test_y"],
        torch.device("cuda"),
    )

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    metrics = train_run(
        args.model, args.cond, args.seed, cfg, out_dir, gd, raw,
        epochs_override=args.epochs, timing_only=args.timing_only,
    )

    record = {
        "started": started,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": sys.argv,
        "recipe": cfg,
        "epochs_effective": metrics["epochs"],
        "timing_only": bool(args.timing_only),
        "environment": environment_record(),
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    if not args.timing_only:
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
