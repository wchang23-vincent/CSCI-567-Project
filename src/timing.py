"""Phase 0 item 6: timing run and budget projection.

Trains 2 epochs of each architecture on C1 `orig` and projects the total GPU time for
Phases 1-3 at several candidate values of E, so the choice of E is grounded in measurement
rather than guessed. Writes artifacts/timing.json.

The first epoch of any run pays cudnn autotuning and CUDA-graph/kernel warmup, so the
projection uses the *second* epoch's time.

Usage:
    python -m src.timing
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import ARTIFACTS, GpuCifar, load_cifar10_numpy  # noqa: E402
from src.models import MODEL_NAMES, build_model  # noqa: E402
from src.train import environment_record, fit_model, load_config  # noqa: E402

CANDIDATE_E = (40, 50, 60, 70, 80, 100)
TIMING_EPOCHS = 2
BUDGET_HOURS = 36.0


def project(sec_per_epoch: dict[str, float], e: int, n_train: int = 50000) -> dict:
    """GPU-hours projection at E epochs. Fractions scale linearly in training-set size."""
    # Phase 2 CV: 5 folds of ResNet-18 on 4/5 of the data.
    cv = 5 * sec_per_epoch["resnet18"] * e * 0.8

    # Phase 1: one orig/seed-0 run per architecture (full 50k).
    p1_vgg = (sec_per_epoch["vgg11"] + sec_per_epoch["vgg19"]) * e
    p1_res = (sec_per_epoch["resnet18"] + sec_per_epoch["resnet50"]) * e

    # Phase 3: per pair, 5 seeds x (C1 + C2 at 50k, C3 + C4 at 50k - n_flagged).
    # n_flagged is unknown until Phase 2; cleanlab typically flags ~5-10% of CIFAR-10 train.
    # Use 0.92 as the size factor for C3/C4 (i.e. assume ~8% removed) and note the sensitivity.
    shrink = 0.92
    def pair_cost(small: str, large: str) -> float:
        per_seed = (sec_per_epoch[small] + sec_per_epoch[large]) * e * (2 + 2 * shrink)
        return per_seed * 5

    p3_vgg = pair_cost("vgg11", "vgg19")
    p3_res = pair_cost("resnet18", "resnet50")

    h = lambda s: s / 3600.0
    primary_total = h(cv) + h(p1_vgg) + h(p3_vgg)
    with_secondary = primary_total + h(p1_res) + h(p3_res)
    return {
        "E": e,
        "phase2_cv_hours": round(h(cv), 2),
        "phase1_vgg_pair_hours": round(h(p1_vgg), 2),
        "phase1_resnet_pair_hours": round(h(p1_res), 2),
        "phase3_vgg_40_runs_hours": round(h(p3_vgg), 2),
        "phase3_resnet_40_runs_hours": round(h(p3_res), 2),
        "TOTAL_primary_only_hours": round(primary_total, 2),
        "TOTAL_with_secondary_hours": round(with_secondary, 2),
        "fits_budget_primary_only": primary_total <= BUDGET_HOURS,
        "fits_budget_with_secondary": with_secondary <= BUDGET_HOURS,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to run on CPU")

    cfg = load_config()
    raw = load_cifar10_numpy()
    gd = GpuCifar(
        raw["train_x"], raw["train_y"], raw["test_x"], raw["test_y"],
        torch.device("cuda"),
    )
    gd.set_train_labels(raw["train_y"])

    all_idx = np.arange(50000, dtype=np.int64)
    results = {}
    for name in MODEL_NAMES:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model, rows, secs = fit_model(
            name, all_idx, cfg, gd, seed=0, epochs=TIMING_EPOCHS, tag=f"timing/{name}"
        )
        n_params = sum(p.numel() for p in model.parameters())
        results[name] = {
            "epoch_seconds": [round(s, 3) for s in secs],
            "sec_per_epoch_used_for_projection": round(secs[-1], 3),
            "first_epoch_seconds": round(secs[0], 3),
            "n_params": int(n_params),
            "peak_gpu_mem_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_gpu_mem_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "train_acc_after_2_epochs": rows[-1]["train_acc"],
            "wall_seconds": round(time.time() - t0, 1),
        }
        print(json.dumps({name: results[name]}, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()

    spe = {k: v["sec_per_epoch_used_for_projection"] for k, v in results.items()}
    projections = [project(spe, e) for e in CANDIDATE_E]

    out = {
        "timing_epochs": TIMING_EPOCHS,
        "budget_hours": BUDGET_HOURS,
        "batch_size": cfg["batch_size"],
        "per_model": results,
        "sec_per_epoch": spe,
        "projections": projections,
        "projection_assumptions": {
            "phase3_C3_C4_size_factor": 0.92,
            "note": "n_flagged is unknown until Phase 2; 0.92 assumes ~8% of the 50k "
                    "training set is flagged and removed in C3/C4.",
        },
        "environment": environment_record(),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS / "timing.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== seconds/epoch (batch 512, bf16, channels_last, GPU-resident data) ===")
    for k, v in spe.items():
        print(f"  {k:<9} {v:8.2f} s/epoch   "
              f"(epoch1 {results[k]['first_epoch_seconds']:.1f}s, "
              f"peak {results[k]['peak_gpu_mem_GiB']:.2f} GiB, "
              f"{results[k]['n_params']/1e6:.1f}M params)")
    print("\n=== projected GPU-hours ===")
    print(f"{'E':>4}  {'Ph2 CV':>7} {'Ph1 VGG':>8} {'Ph3 VGG':>8} "
          f"{'PRIMARY':>8} {'+2nd pair':>10}  fits 36h?")
    for p in projections:
        print(f"{p['E']:>4}  {p['phase2_cv_hours']:>7.2f} {p['phase1_vgg_pair_hours']:>8.2f} "
              f"{p['phase3_vgg_40_runs_hours']:>8.2f} {p['TOTAL_primary_only_hours']:>8.2f} "
              f"{p['TOTAL_with_secondary_hours']:>10.2f}  "
              f"{'yes' if p['fits_budget_primary_only'] else 'NO':>4}"
              f"{' / +2nd yes' if p['fits_budget_with_secondary'] else ' / +2nd no'}")
    print(f"\nwrote {ARTIFACTS / 'timing.json'}")


if __name__ == "__main__":
    main()
