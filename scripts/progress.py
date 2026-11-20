"""Compact progress report for the long Phase 3 run.

    .venv/Scripts/python.exe scripts/progress.py

Reads only what is already on disk (done.flag, config.json, train_log.csv), so it is safe to
run at any time while training is in flight.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
CONDS = ("orig", "relabel", "remove_flagged", "remove_random")
PAIRS = {"primary": ("vgg11", "vgg19"), "secondary": ("resnet18", "resnet50")}
SEEDS = range(5)


def main() -> None:
    finished, running, missing = {}, {}, []
    for group, models in PAIRS.items():
        for m in models:
            for c in CONDS:
                for s in SEEDS:
                    d = RUNS / f"{m}_{c}_seed{s}"
                    if (d / "done.flag").exists():
                        try:
                            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                            finished[d.name] = cfg["metrics"]
                        except Exception:
                            finished[d.name] = {}
                    elif (d / "train_log.csv").exists():
                        rows = (d / "train_log.csv").read_text(encoding="utf-8").splitlines()
                        running[d.name] = max(0, len(rows) - 1)
                    else:
                        missing.append((group, d.name))

    tot = sum(len(v) * len(CONDS) * len(SEEDS) for v in PAIRS.values())
    print(f"Phase 3: {len(finished)}/{tot} runs finished, "
          f"{len(running)} in flight, {len(missing)} not started")

    for group, models in PAIRS.items():
        done_g = sum(1 for n in finished if n.split('_')[0] in models)
        print(f"  {group:<9} ({'/'.join(models)}): {done_g}/{len(models)*20}")

    if running:
        for n, ep in running.items():
            print(f"  in flight: {n} at epoch {ep}/100")

    if finished:
        secs = [m.get("wall_seconds", 0) for m in finished.values() if m]
        print(f"  mean wall per finished run: {sum(secs)/max(1,len(secs)):.0f} s "
              f"({sum(secs)/3600:.2f} GPU-hours so far in Phase 3)")

        # Remaining estimate. Prefer this machine's own finished runs for a model; for a model
        # that has not finished anything yet, fall back to the Phase 0 timing run rather than
        # borrowing another model's time -- ResNet-50 costs ~9x VGG-11 per epoch, so borrowing
        # understates the total by hours.
        per_model: dict[str, list[float]] = {}
        for n, m in finished.items():
            if m:
                per_model.setdefault(m["model"], []).append(m["wall_seconds"])
        avg = {k: sum(v) / len(v) for k, v in per_model.items()}

        fallback: dict[str, float] = {}
        tj = REPO / "artifacts" / "timing.json"
        if tj.exists():
            t = json.loads(tj.read_text(encoding="utf-8"))
            epochs = 100
            for k, spe in t.get("sec_per_epoch", {}).items():
                fallback[k] = spe * epochs + 20.0   # +20 s one-off CUDA warmup per process

        def cost(model: str) -> float:
            if model in avg:
                return avg[model]
            return fallback.get(model, max(avg.values()) if avg else 0.0)

        est_from_fallback = {m for _, n in missing for m in [n.split("_")[0]] if m not in avg}
        rem = sum(cost(name.split("_")[0]) for _, name in missing)
        rem += sum(cost(n.split("_")[0]) * (1 - ep / 100) for n, ep in running.items())
        if rem:
            eta = time.strftime("%H:%M", time.localtime(time.time() + rem))
            note = (f"  (models still estimated from the Phase 0 timing run: "
                    f"{', '.join(sorted(est_from_fallback))})" if est_from_fallback else "")
            print(f"  estimated remaining: {rem/3600:.2f} h  (ETA ~{eta}){note}")

    fails = RUNS / "failures.log"
    if fails.exists():
        txt = fails.read_text(encoding="utf-8").strip()
        if txt:
            print("\nFAILURES recorded:")
            print(txt)
    else:
        print("  no failures recorded")


if __name__ == "__main__":
    main()
