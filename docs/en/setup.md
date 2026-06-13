# Environment Setup

This project uses **only** the root `environment.yml` to define the conda environment and Python dependencies. There is no `pyproject.toml` or separate install script.

## Prerequisites

- Miniforge/Miniconda/Anaconda installed
- **NVIDIA GPU** server with a driver compatible with the chosen CUDA tag

## Create Environment

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

## Update Environment

After dependency changes:

```bash
conda env update -f environment.yml --prune
```

## What `environment.yml` Contains

| Source | Packages | Purpose |
|--------|----------|---------|
| conda | `python=3.11` | Python version |
| conda | `pytorch` + `pytorch-cuda=12.4` | GPU PyTorch |
| conda | `numpy`, `matplotlib`, `seaborn`, `scipy` | numerics and plotting |
| pip | `uproot`, `awkward` | ROOT I/O |
| pip | `boost-histogram` | histograms and ROOT output |

If your server uses a different CUDA version, edit `pytorch-cuda`, e.g.:

```yaml
  - pytorch-cuda=12.1
```

## Verify Installation

```bash
conda activate ecalxformer
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Run Training

After the environment is ready, run from `src/` (no `pip install -e .` required):

```bash
conda activate ecalxformer
cd src
python train.py
```

This loads `src/config/config.py` by default. Edit that file for data paths and hyperparameters.

> **Single-GPU training:** only one GPU is supported; use `python train.py` — do not use `torchrun` or multi-GPU launchers.

## Related Files

- `environment.yml` — single source of truth for env/deps
- `src/config/config.py` — default training config
- [configuration.md](configuration.md) — training parameters (`TrainingConfig`)
- [training.md](training.md) — training workflow
