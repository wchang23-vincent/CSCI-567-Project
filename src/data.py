"""CIFAR-10 data handling, GPU-resident input pipeline, and label-error bookkeeping.

Everything here is device-agnostic: no hard-coded paths outside the repo root, no GPU names,
no batch sizes. The pipeline keeps CIFAR-10 on the GPU as uint8 and does random-crop/flip on
the GPU so the CPU is never the bottleneck (TASK.md, Phase 0).

Run as a script to (re)build the test-set label-error artifacts:

    python -m src.data
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
EXTERNAL = REPO / "external"
ARTIFACTS = REPO / "artifacts"

CIFAR10_ROOT = EXTERNAL / "cifar10"
LABEL_ERRORS = EXTERNAL / "label-errors"
CIFAR10H = EXTERNAL / "cifar-10h"

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
NUM_CLASSES = 10

# Standard CIFAR-10 channel statistics.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

PAD = 4
CROP = 32


# --------------------------------------------------------------------------------------- #
# raw dataset
# --------------------------------------------------------------------------------------- #
def load_cifar10_numpy() -> dict[str, np.ndarray]:
    """Load CIFAR-10 as uint8 NHWC arrays plus int64 labels, via torchvision.

    Download must already have happened (see scripts/run_phase0.sh); download=False here so a
    silent re-download never happens mid-experiment.
    """
    from torchvision.datasets import CIFAR10

    tr = CIFAR10(str(CIFAR10_ROOT), train=True, download=False)
    te = CIFAR10(str(CIFAR10_ROOT), train=False, download=False)
    assert tuple(tr.classes) == CLASSES, tr.classes
    out = {
        "train_x": np.ascontiguousarray(tr.data),           # (50000, 32, 32, 3) uint8
        "train_y": np.asarray(tr.targets, dtype=np.int64),  # (50000,)
        "test_x": np.ascontiguousarray(te.data),            # (10000, 32, 32, 3) uint8
        "test_y": np.asarray(te.targets, dtype=np.int64),   # (10000,)
    }
    assert out["train_x"].shape == (50000, 32, 32, 3)
    assert out["test_x"].shape == (10000, 32, 32, 3)
    return out


# --------------------------------------------------------------------------------------- #
# Northcutt et al. test-set label errors
# --------------------------------------------------------------------------------------- #
# A flagged example counts as a label error iff at most 2 of the 5 MTurk workers chose the
# given label, i.e. a majority agreed the original label is wrong. This rule reproduces the
# paper's count of 54 for CIFAR-10 exactly; see LOG.md 2026-11-20 02:20 for the enumeration of
# the alternatives that do not.
MAX_GIVEN_VOTES_FOR_ERROR = 2
MTURK_KEYS = ("given", "guessed", "neither", "both")


def load_mturk() -> dict[str, np.ndarray]:
    """Parse mturk/cifar10_mturk.json into aligned arrays."""
    with open(LABEL_ERRORS / "mturk" / "cifar10_mturk.json", encoding="utf-8") as f:
        records = json.load(f)
    idx = np.array([r["id"] for r in records], dtype=np.int64)
    given = np.array([r["given_original_label"] for r in records], dtype=np.int64)
    guessed = np.array([r["our_guessed_label"] for r in records], dtype=np.int64)
    votes = np.array(
        [[r["mturk"][k] for k in MTURK_KEYS] for r in records], dtype=np.int64
    )
    assert idx.shape == given.shape == guessed.shape == (len(records),)
    assert (votes.sum(1) == 5).all(), "every example should have exactly 5 worker votes"
    return {"idx": idx, "given": given, "guessed": guessed, "votes": votes}


def build_test_label_errors() -> dict[str, np.ndarray | int]:
    """Derive slice (a)/(b), corrected labels, and the ambiguous group.

    Returns a dict whose arrays are all indexed into the 10000-example CIFAR-10 test set.
    """
    orig = np.load(
        LABEL_ERRORS / "original_test_labels" / "cifar10_test_set_original_labels.npy"
    ).astype(np.int64)
    pyx = np.load(
        LABEL_ERRORS
        / "cross_validated_predicted_probabilities"
        / "cifar10_test_set_pyx.npy"
    ).astype(np.float64)
    pred = np.load(
        LABEL_ERRORS
        / "cross_validated_predicted_labels"
        / "cifar10_test_set_pyx_argmax_predicted_labels.npy"
    ).astype(np.int64)

    assert orig.shape == (10000,) and pyx.shape == (10000, 10) and pred.shape == (10000,)
    # The repo README swaps the descriptions of these two folders; verify what they really are.
    assert (pyx.argmax(1) == pred).all(), "pyx argmax must equal the predicted-labels file"

    mt = load_mturk()
    # The MTurk 'id' must be a direct index into the CIFAR-10 test set.
    assert (orig[mt["idx"]] == mt["given"]).all()
    assert (pred[mt["idx"]] == mt["guessed"]).all()

    given_votes = mt["votes"][:, 0]
    is_error = given_votes <= MAX_GIVEN_VOTES_FOR_ERROR

    err_idx = mt["idx"][is_error]
    err_votes = mt["votes"][is_error]
    err_guessed = mt["guessed"][is_error]

    # Within an error, decide among the three non-'given' options by strict argmax.
    non_given = err_votes[:, 1:]                       # columns: guessed, neither, both
    top = non_given.max(axis=1, keepdims=True)
    n_at_top = (non_given == top).sum(axis=1)
    which = non_given.argmax(axis=1)
    has_single = (n_at_top == 1) & (which == 0)        # 'guessed' is the strict winner

    corrected_idx = err_idx[has_single]
    corrected_lab = err_guessed[has_single]
    ambiguous_idx = err_idx[~has_single]
    amb_kind = np.where(
        n_at_top[~has_single] > 1, 3, which[~has_single]
    )  # 1 neither, 2 both, 3 tie

    flagged_not_error_idx = mt["idx"][~is_error]

    corrected_full = orig.copy()
    corrected_full[corrected_idx] = corrected_lab

    return {
        "orig_labels": orig,
        "pyx": pyx,
        "mturk_flagged_idx": np.sort(mt["idx"]),
        "error_idx": np.sort(err_idx),                       # slice (b), n = 54
        "correct_idx": np.setdiff1d(np.arange(10000), err_idx),  # slice (a), n = 9946
        "corrected_idx": np.sort(corrected_idx),             # n = 36
        "corrected_labels_at_idx": corrected_lab[np.argsort(corrected_idx)],
        "corrected_full": corrected_full,
        "ambiguous_idx": np.sort(ambiguous_idx),             # n = 18
        "ambiguous_kind": amb_kind[np.argsort(ambiguous_idx)],
        "flagged_not_error_idx": np.sort(flagged_not_error_idx),  # n = 221
        "n_flagged": int(len(mt["idx"])),
    }


def load_cifar10h() -> dict[str, np.ndarray]:
    probs = np.load(CIFAR10H / "data" / "cifar10h-probs.npy").astype(np.float64)
    counts = np.load(CIFAR10H / "data" / "cifar10h-counts.npy").astype(np.int64)
    assert probs.shape == (10000, 10), probs.shape
    assert counts.shape == (10000, 10), counts.shape
    assert np.allclose(probs.sum(1), 1.0)
    return {"probs": probs, "counts": counts}


# --------------------------------------------------------------------------------------- #
# GPU-resident input pipeline
# --------------------------------------------------------------------------------------- #
class GpuCifar:
    """Holds CIFAR-10 on the GPU as uint8 and emits augmented, normalized batches.

    The training images are pre-padded once to (32 + 2*PAD)^2 because zero padding is
    deterministic. Each batch then costs one gather: per-sample crop offsets and horizontal
    flips are folded into the row/column index arithmetic.

    Data is kept NHWC, so the final ``permute(0, 3, 1, 2)`` yields an NCHW tensor whose strides
    are exactly ``torch.channels_last`` -- no copy needed to get the memory format the 3090's
    tensor cores want.
    """

    def __init__(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        device: torch.device,
    ) -> None:
        self.device = device
        tx = torch.from_numpy(train_x).to(device)                     # (N,32,32,3) uint8
        self.train_x_pad = F.pad(tx, (0, 0, PAD, PAD, PAD, PAD)).contiguous()
        self.train_y = torch.from_numpy(train_y).to(device)
        self.test_x = torch.from_numpy(test_x).to(device).contiguous()
        self.test_y = torch.from_numpy(test_y).to(device)
        self.n_train = int(self.train_y.numel())
        self.n_test = int(self.test_y.numel())

        self._mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255.0
        self._std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255.0
        self._ar = torch.arange(CROP, device=device)

    def _finish(self, nhwc_u8: torch.Tensor) -> torch.Tensor:
        """uint8 NHWC -> normalized float32 NCHW in channels_last memory format."""
        x = nhwc_u8.permute(0, 3, 1, 2).float()
        return (x - self._mean) / self._std

    def train_batch(self, bidx: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Augmented training batch for the given sample indices."""
        n = bidx.numel()
        imgs = self.train_x_pad[bidx]                                  # (n,40,40,3)

        span = 2 * PAD + 1
        off = torch.randint(0, span, (2, n), device=self.device, generator=gen)
        rows = off[0].unsqueeze(1) + self._ar                          # (n,32)
        cols = off[1].unsqueeze(1) + self._ar                          # (n,32)

        # Fold the horizontal flip into the column indices.
        flip = torch.rand(n, device=self.device, generator=gen) < 0.5
        cols = torch.where(flip.unsqueeze(1), cols.flip(1), cols)

        bn = torch.arange(n, device=self.device).view(n, 1, 1)
        crop = imgs[bn, rows.unsqueeze(2), cols.unsqueeze(1)]          # (n,32,32,3)
        return self._finish(crop), self.train_y[bidx]

    def test_batches(self, batch_size: int):
        """Un-augmented test batches, in order."""
        for s in range(0, self.n_test, batch_size):
            sl = slice(s, min(s + batch_size, self.n_test))
            yield self._finish(self.test_x[sl]), self.test_y[sl]

    def eval_batches_from_train(self, idx: torch.Tensor, batch_size: int):
        """Un-augmented batches of *training* images, for measuring train accuracy."""
        center = slice(PAD, PAD + CROP)
        for s in range(0, idx.numel(), batch_size):
            b = idx[s : s + batch_size]
            yield self._finish(self.train_x_pad[b][:, center, center, :]), b

    def set_train_labels(self, y: np.ndarray) -> None:
        """Swap in condition-specific training labels (C2 relabel)."""
        assert y.shape == (self.n_train,), y.shape
        self.train_y = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(self.device)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    d = build_test_label_errors()
    raw = load_cifar10_numpy()

    # torchvision's test-set order must match the label-errors files.
    assert (raw["test_y"] == d["orig_labels"]).all(), (
        "torchvision CIFAR-10 test labels disagree with label-errors original_test_labels"
    )

    h = load_cifar10h()
    agree = float((h["probs"].argmax(1) == d["orig_labels"]).mean())

    np.save(ARTIFACTS / "test_error_idx.npy", d["error_idx"])
    np.save(ARTIFACTS / "test_correct_idx.npy", d["correct_idx"])
    np.save(ARTIFACTS / "test_corrected_idx.npy", d["corrected_idx"])
    np.save(ARTIFACTS / "test_corrected_labels_at_idx.npy", d["corrected_labels_at_idx"])
    np.save(ARTIFACTS / "test_corrected_full.npy", d["corrected_full"])
    np.save(ARTIFACTS / "test_ambiguous_idx.npy", d["ambiguous_idx"])
    np.save(ARTIFACTS / "test_ambiguous_kind.npy", d["ambiguous_kind"])
    np.save(ARTIFACTS / "test_flagged_not_error_idx.npy", d["flagged_not_error_idx"])
    np.save(ARTIFACTS / "test_mturk_flagged_idx.npy", d["mturk_flagged_idx"])

    kinds = {1: "neither", 2: "both(multi-label)", 3: "tie"}
    amb_counts = {
        name: int((d["ambiguous_kind"] == k).sum()) for k, name in kinds.items()
    }
    summary = {
        "n_test": 10000,
        "n_cleanlab_flagged_sent_to_mturk": d["n_flagged"],
        "n_label_errors_slice_b": int(len(d["error_idx"])),
        "n_correct_slice_a": int(len(d["correct_idx"])),
        "n_with_single_corrected_label": int(len(d["corrected_idx"])),
        "n_ambiguous_excluded_from_corrected": int(len(d["ambiguous_idx"])),
        "ambiguous_breakdown": amb_counts,
        "n_flagged_but_not_confirmed_error": int(len(d["flagged_not_error_idx"])),
        "error_rule": "at most 2 of 5 MTurk workers chose the given label",
        "cifar10h_argmax_agreement_with_original": agree,
        "torchvision_test_order_matches_label_errors": True,
    }
    with open(ARTIFACTS / "test_label_errors_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
