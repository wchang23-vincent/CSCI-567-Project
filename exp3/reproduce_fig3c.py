"""Exp 3. Evaluate fixed CIFAR-10 checkpoints on the two VGG points in Fig. 3c."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
# Northcutt et al., Table S2. Original and corrected top-1 hits out of 18.
# Used only when writing the comparison, never for inference or selecting images.
PAPER_HITS = {"vgg11_bn": (5, 12), "vgg19_bn": (9, 7)}
VGG_SHA = "3634f6df9e039aac29378858d3a925ef0ec9308b6de9eddf054c419af49c53df"


def sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_data(path):
    with np.load(path, allow_pickle=False) as arrays:
        data = dict(arrays)
    x, y = data["test_images"], data["original_labels"]
    if x.shape != (10000, 32, 32, 3) or x.dtype != np.uint8 or y.shape != (10000,):
        raise ValueError("Expected 10,000 CIFAR-10 test images in RGB order and their labels.")
    for key, n in [("paper18", 18), ("team36", 36), ("error54", 54)]:
        idx = data[key + "_idx"]
        if idx.shape != (n,) or not np.all((0 <= idx) & (idx < len(y))) or len(set(idx)) != n:
            raise ValueError(f"Invalid indices for {key}")
        if key != "error54":
            alt = data[key + "_labels"]
            if alt.shape != (n,) or not np.all((alt >= 0) & (alt < 10) & (alt != y[idx])):
                raise ValueError(f"Invalid corrected labels for {key}")
    paper = set(zip(data["paper18_idx"], data["paper18_labels"]))
    team = set(zip(data["team36_idx"], data["team36_labels"]))
    if not paper <= team or not set(data["team36_idx"]) <= set(data["error54_idx"]):
        raise ValueError("Expected nested subsets with consistent corrections.")
    return data


def load_model(folder, name, info):
    # The public classifier has three linear layers. Use its matching architecture.
    source = folder / "cifar10_models/vgg.py"
    weights = folder / info["file"]
    if sha256(source) != VGG_SHA or sha256(weights) != info["sha256"]:
        raise ValueError(f"Check the Step 1 architecture and weights for {name}.")
    spec = importlib.util.spec_from_file_location("exp3_vgg", source)
    vgg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vgg)
    model = getattr(vgg, name)(pretrained=False, init_weights=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def predict(model, images, meta, device, batch_size):
    model = model.to(device)
    mean = torch.tensor(meta["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(meta["std"], device=device).view(1, 3, 1, 1)
    batches = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(images[start:start + batch_size]).permute(0, 3, 1, 2)
        x = x.to(device=device, dtype=torch.float32) / 255.0
        batches.append(model((x - mean) / std).cpu().numpy())
    logits = np.concatenate(batches)
    if logits.shape != (len(images), 10) or not np.isfinite(logits).all():
        raise ValueError("Unexpected output shape or non-finite logits.")
    return logits


def evaluate(logits, data):
    pred = logits.argmax(axis=1)
    old = data["original_labels"]
    if logits.shape != (len(old), 10):
        raise ValueError("Evaluation requires one row per test image in original order.")
    rows = {}
    for key in ("full", "paper18", "team36", "error54"):
        idx = np.arange(len(old)) if key == "full" else data[key + "_idx"]
        hits = int((pred[idx] == old[idx]).sum())
        row = {"n": len(idx), "original_hits": hits, "original_pct": 100 * hits / len(idx)}
        if key in ("paper18", "team36"):
            corrected = int((pred[idx] == data[key + "_labels"]).sum())
            row.update(corrected_hits=corrected, corrected_pct=100 * corrected / len(idx),
                       other_hits=len(idx) - hits - corrected)
        rows[key] = row
    return rows

def save_results(out, logits, data, metadata):
    out.mkdir(parents=True, exist_ok=True)
    scores = {name: evaluate(arr, data) for name, arr in logits.items()}
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "subset", "n", "original_hits", "original_pct",
                         "corrected_hits", "corrected_pct", "paper_original_pct",
                         "paper_corrected_pct"])
        for name, groups in scores.items():
            for key, row in groups.items():
                reference = [f"{100 * h / 18:.2f}" for h in PAPER_HITS[name]]
                writer.writerow([name, key, row["n"], row["original_hits"],
                                 round(row["original_pct"], 2), row.get("corrected_hits", ""),
                                 round(row["corrected_pct"], 2) if "corrected_pct" in row else "",
                                 *(reference if key == "paper18" else ["", ""])])
    classes = data["classes"]
    paper = dict(zip(data["paper18_idx"], classes[data["paper18_labels"]]))
    team = dict(zip(data["team36_idx"], classes[data["team36_labels"]]))
    preds = {k: classes[v.argmax(1)] for k, v in logits.items()}
    with (out / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_index", "original", "paper18_label", "team36_label", *preds])
        for i in sorted(data["error54_idx"]):
            writer.writerow([i, classes[data["original_labels"][i]], paper.get(i, ""),
                             team.get(i, ""), *(p[i] for p in preds.values())])
    for name, arr in logits.items():
        np.save(out / f"{name}_logits.npy", arr)
    report = {"run": metadata, "scores": scores}
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print((out / "comparison.csv").read_text())
    print("Results saved in", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parent / "external/exp3")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Check four images without writing results.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime or use --device cpu.")
    folder = args.inputs / "huyvnphan"
    meta = json.loads((folder / "manifest.json").read_text())
    path = args.inputs / "data/cifar10_exp3.npz"
    data = read_data(path)
    images = data["test_images"][:4] if args.smoke else data["test_images"]
    print(f"Using {args.device} on {len(images)} images per model.", flush=True)
    logits = {}
    for name in PAPER_HITS:
        model = load_model(folder, name, meta["weights"][name])
        logits[name] = predict(model, images, meta, args.device, args.batch_size)
        del model
        print(name, "logits", logits[name].shape, flush=True)
    if args.smoke:
        print("Smoke check passed. No metrics or predictions saved.")
        return
    run = dict(torch=str(torch.__version__), numpy=np.__version__, device=args.device,
               gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
               batch_size=args.batch_size, inputs_sha256=sha256(path), checkpoints=meta)
    save_results(args.out, logits, data, run)


if __name__ == "__main__":
    main()
