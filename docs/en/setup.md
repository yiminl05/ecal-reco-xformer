# Environment Setup

This project supports **two optional** installation paths:

| Option | File | Best for |
|--------|------|----------|
| **A. Conda (recommended)** | `environment.yml` | New GPU servers; one-step CUDA PyTorch via conda |
| **B. pip** | `pyproject.toml` | Existing virtualenvs; editable `pip install -e .` |

## Prerequisites

- Python **3.11+**
- **NVIDIA GPU** with a driver compatible with your CUDA tag
- Option A: Miniforge/Miniconda/Anaconda installed
- Option B: `pip` and `venv` available

---

## Option A: Conda (recommended)

### Create environment

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

### Update environment

After dependency changes:

```bash
conda env update -f environment.yml --prune
```

### What `environment.yml` contains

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

---

## Option B: pip + pyproject.toml

### Create a virtualenv and install

```bash
git clone <repository-url>
cd ecal-reco-xformer
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install CUDA-matched PyTorch first (example: CUDA 12.4)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Editable install of this project and its Python deps
pip install -e .

# Optional: test dependencies
pip install -e ".[dev]"
```

> **Note:** `pyproject.toml` lists `torch`, but GPU wheels must be chosen from [pytorch.org](https://pytorch.org/). Install `torch` **first**, then run `pip install -e .`.

### Main dependencies in `pyproject.toml`

Aligned with `environment.yml`: `numpy`, `matplotlib`, `seaborn`, `scipy`, `torch`, `uproot`, `awkward`, `boost-histogram`. Optional extra `[dev]` includes `pytest`.

---

## Verify installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Run training

After the environment is ready, run from `src/`:

```bash
cd src
python train.py
```

This loads `src/config/config.py` by default. Edit that file for data paths and hyperparameters.

> **Single-GPU training:** only one GPU is supported; use `python train.py` — do not use `torchrun` or multi-GPU launchers.

## Related files

- `environment.yml` — Option A: conda environment
- `pyproject.toml` — Option B: pip project and dependencies
- `src/config/config.py` — default training config
- [configuration.md](configuration.md) — training parameters (`TrainingConfig`)
- [training.md](training.md) — training workflow
