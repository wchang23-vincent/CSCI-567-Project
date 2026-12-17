# Experiment 3 · Pretrained VGG inference on CIFAR-10

This comparison covers the VGG-11 BN and VGG-19 BN points in [Figure 3c and Table S2](https://arxiv.org/pdf/2103.14749#page=23). The public run uses one checkpoint per model. We could not verify whether these are the exact weights used in the paper. A separate comparison uses five pairs of previously trained Exp 1 models.

[Report figure](figures/fig3c_vgg.pdf) · [Public results](results/comparison.csv) · [Five-seed comparison](results/paper18_seeds.csv)

## Reproduce the report from a fresh team checkout

Run these commands from the repository root with NumPy and Matplotlib installed. This path works offline on CPU. The checkout includes the two public logit arrays and uses the team's tracked `artifacts/`, `runs/` and `src/viz.py`.

```bash
python exp3/verify_results.py
python exp3/compare_c1_seeds.py
python -m exp3.plot_fig3c
```

1. Recompute the public scores from saved logits. Check the original label hash, 54 predictions, subset sizes and score tables. The verifier restores original labels from `artifacts/test_corrected_full.npy` using the original classes in [votes54.csv](inputs/votes54.csv).
2. Rebuild both `paper18_*.csv` files from the five completed C1 run pairs and the public results.
3. Regenerate both figure formats. Font rendering can vary by platform.

For a quick check, VGG-11 and VGG-19 match 5 and 6 original labels respectively on the 18-image subset. Both match 10 corrected labels.

## Optional full inference

### Prepare inputs from public sources

Use NumPy, PyTorch and a compatible torchvision installation. These shell commands use a fresh `external/exp3/` directory. The repository ignores `external/` and does not include model weights or CIFAR-10 images.

1. Download the [public weight archive](https://drive.google.com/file/d/17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq/view) linked by the [model authors](https://github.com/huyvnphan/PyTorch_CIFAR10/tree/641cac24371b17052b9bb6e56af1c83b5e97cd7f). Extract only `vgg11_bn.pt` and `vgg19_bn.pt` into `external/exp3/huyvnphan/cifar10_models/state_dicts/`, creating that directory as needed.
2. Fetch the matching architecture and prepare the test split. The preparation script checks the label and vote file hashes and compares the reconstructed subsets with the team artifacts.

```bash
python exp3/prepare_data.py
model_dir=external/exp3/huyvnphan
mkdir -p "$model_dir/cifar10_models"
cp exp3/inputs/manifest.json "$model_dir/manifest.json"
curl -fL https://raw.githubusercontent.com/huyvnphan/PyTorch_CIFAR10/641cac24371b17052b9bb6e56af1c83b5e97cd7f/cifar10_models/vgg.py -o "$model_dir/cifar10_models/vgg.py"
```

### Run locally or on ACCESS

```bash
python exp3/reproduce_fig3c.py --smoke
python exp3/reproduce_fig3c.py --batch-size 128 --out external/exp3/rerun
```

The first command verifies the architecture and weight hashes and runs four images per model. The second evaluates all 10,000 images using CUDA if available and CPU otherwise. Compare the new CSVs against `exp3/results/`. Omitting `--out` replaces the public results in that directory.

### Run on Colab

If you already have the team's `Exp3_Run.zip`, use it directly. Otherwise, after preparing inputs above, create a local bundle from the repository root with the following command.

```bash
zip -0 exp3/Exp3_Run.zip exp3/reproduce_fig3c.py external/exp3/data/cifar10_exp3.npz \
  external/exp3/huyvnphan/manifest.json external/exp3/huyvnphan/cifar10_models/vgg.py \
  external/exp3/huyvnphan/cifar10_models/state_dicts/vgg11_bn.pt \
  external/exp3/huyvnphan/cifar10_models/state_dicts/vgg19_bn.pt
```

Open [Exp3_Colab.ipynb](Exp3_Colab.ipynb) in a fresh Colab runtime. Upload `Exp3_Run.zip` in the Files sidebar and run all cells. The last cell downloads `Exp3_Results.zip`. Compare its contents to the committed public outputs before replacing any files.

## Reading the outputs

| Subset | Original-label column | Corrected-label column |
| --- | --- | --- |
| full | Top-1 accuracy on all 10,000 images | Blank |
| paper18 | Figure 3c horizontal axis | Figure 3c vertical axis, at least three of five workers chose the alternative |
| team36 | Original-label agreement on the team's 36 | Agreement with the team's alternative labels |
| error54 | Original-label agreement on all 54 cases | Blank |

The paper18 images are included in team36, and team36 is included in error54. Each image has one top-1 prediction per network. A third class can match neither label. The original and corrected percentages need not sum to 100.

- `comparison.csv` gives counts and percentages. The final two columns hold the published Table S2 values only for paper18.
- `predictions.csv` includes the 54 test indices and predictions. An empty corrected label means the corresponding rule did not accept a replacement.
- `metrics.json` records scores, versions, device, input hash and checkpoint metadata.
- `vgg11_bn_logits.npy` and `vgg19_bn_logits.npy` contain float32 arrays of shape (10000, 10) in CIFAR-10 test order. Use row indices directly, without sorting or shuffling.

## Supplementary C1 seed comparison

The script reads the committed `predictions.csv` and `comparison.csv` from
`exp3/results/` and the Exp 1 logits under `runs/`.
The script selects the 18 rows with a nonempty `paper18_label` and pairs VGG-11
and VGG-19 by seed (0–4). It excludes pilot runs and conditions C2–C4.

- `results/paper18_seeds.csv` compares Table S2, the two public checkpoints and
  the five C1 pairs. The last two rows give the mean and sample standard
  deviation across C1 seeds only. A paper-direction reversal requires VGG-19
  to lead strictly on original labels and VGG-11 to lead strictly on corrected
  labels for the same pair. Ties do not count.
- `results/paper18_predictions.csv` lists the image indices, labels, public
  predictions (columns ending in `_bn`) and all ten C1 predictions.

All five pairs use the same 18 images. The public networks have three linear
classifier layers and the team networks have one. The public and team runs
differ in more than the random seed. This supplementary comparison does not
change the main C1 versus C2 analysis.

### Report figure

Run `python -m exp3.plot_fig3c` from the repository root after creating
`exp3/results/paper18_seeds.csv`. The plot uses NumPy, Matplotlib and the
shared style in `src/viz.py`. It writes [a vector PDF](figures/fig3c_vgg.pdf)
and [a 300 dpi PNG](figures/fig3c_vgg.png).

Panel (a) uses the axes of Figure 3c for the two published VGG points and
the two public checkpoints. Panel (b) reports VGG-19 minus VGG-11 in
percentage points for each label set. The script recovers integer hit counts
out of 18 before computing gaps and the five-seed C1 mean to avoid subtracting
rounded percentages. Negative gaps favor VGG-11. Positive gaps favor VGG-19.

## Inputs and provenance

The [public model repository](https://github.com/huyvnphan/PyTorch_CIFAR10/tree/641cac24371b17052b9bb6e56af1c83b5e97cd7f) lists full-test accuracies of 92.39% and 93.95% for VGG-11 BN and VGG-19 BN. Use these for checking the input pipeline. Both models run in evaluation mode using float32. RGB values are divided by 255 and normalized with the public repository's mean and standard deviation from `external/exp3/huyvnphan/manifest.json`.

The [original dataset](https://www.cs.toronto.edu/~kriz/cifar.html) and [published votes](https://github.com/cleanlab/label-errors/blob/6d5d6b31a13216290afc40e5c6319399c4d15c06/mturk/cifar10_mturk.json) are the inputs to [prepare_data.py](prepare_data.py). The script regenerates the 54-row vote extract in `external/exp3/data/votes54.csv`. The [checkpoint manifest](inputs/manifest.json) records preprocessing constants, hashes and source revision.
