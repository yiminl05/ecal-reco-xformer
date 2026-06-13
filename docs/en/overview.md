# Overview

## Task Definition

- **Task type:** supervised regression
- **Target:** regress cluster truth energy `sig_flux_eTot` (GeV) from cell-level ECAL information
- **Input:**
  - variable-length cell token sequence (8-D per token)
  - one global CLS token (3-D)
- **Output:** scalar prediction `pred` (reconstructed energy, GeV)

## Framework Highlights

- Variable-length tokens with padding masks
- Optimizer-step logging and step-level early stopping
- Auto-incremented run directories for experiment tracking
- GPU memory and wall-time monitoring
- Plots and ROOT outputs aligned with GNN baselines
- **Single-GPU only:** training and evaluation run in one process on one GPU; no DDP, `torchrun`, or multi-GPU DataParallel

## Recommended Reading Order

0. [setup.md](setup.md) — install the conda environment
1. [data-and-features.md](data-and-features.md)
2. [model-architecture.md](model-architecture.md)
3. [training.md](training.md)
4. [configuration.md](configuration.md)
5. [outputs-and-metrics.md](outputs-and-metrics.md)
6. [tuning-and-comparison.md](tuning-and-comparison.md)
