# Experiment Status

All main experiments are complete as of December 12, 2026.

## Completion Summary

| Phase | Description | Status |
|---|---|---|
| 0 | Environment and data preparation | Complete |
| 1 | Sanity runs and prevalence analysis | Complete |
| 2 | Cleanlab detection and training conditions | Complete |
| 3 | Main training experiments | 80/80 |
| 4 | Statistical analysis and figures | Complete |

## Training Runs

| Model | Completed |
|---|---:|
| VGG-11 | 20/20 |
| VGG-19 | 20/20 |
| ResNet-18 | 20/20 |
| ResNet-50 | 20/20 |
| Total | 80/80 |

## Environment

- GPU: NVIDIA RTX 3090 (24 GB)
- OS: Windows 11
- Python: 3.14.7
- PyTorch: 2.11.0+cu128
- CUDA: 12.8
- Epochs: 100
- Batch size: 512
- Seeds: 0, 1, 2, 3, 4
- Total GPU time: approximately 14.6 hours

## Dataset Summary

- CIFAR-10 training images: 50,000
- CIFAR-10 test images: 10,000
- Cleanlab-flagged training images: 1,322
- Human-confirmed test label errors: 54

## Outputs

- `RESULTS.md`: Numerical results and confidence intervals
- `artifacts/phase4_results.json`: Structured results
- `figures/`: Experimental visualizations
- `runs/`: Saved predictions and training records
- `LOG.md`: Detailed execution history
- `DEVIATIONS.md`: Methodological decisions

Two Windows Update interruptions occurred during training.
Incomplete runs were restarted, and all 80 main runs were
subsequently completed.

## Reproduce Results

```bash
.venv/Scripts/python.exe -m src.analyze
```

To run both architecture pairs:

```bash
scripts/run_main.sh --with-secondary
```

See `README.md` for setup and reproduction instructions.