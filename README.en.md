# ⚡ ecal-reco-xformer

**🌐 Language / 语言:** **English** · [简体中文](./README.md)

Transformer-based ECAL energy reconstruction framework (**ECAL** **Reco** **X**former).

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](environment.yml)

## ✨ Features

- 🔢 **Variable-length cell regression:** 8-D cell tokens + 3-D CLS token, with padding masks and `max_cells_cap` truncation
- 📝 **Config-driven training:** all hyperparameters via `TrainingConfig` / config files; CLI exposes only `--config`
- 📈 **Step-level monitoring:** optimizer-step loss, GPU memory, early stopping, and diagnostic plots
- 📂 **Auto-numbered runs:** each run writes to `output/run_XXXX/` without overwriting past results
- 🔗 **GNN-aligned outputs:** resolution, efficiency curves, and ROOT diagnostics for direct GNN comparison

## 📑 Table of Contents

- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Configuration](#️-configuration)
- [Outputs](#-outputs)
- [Documentation](#-documentation)
- [Project Structure](#️-project-structure)
- [Development](#️-development)
- [License](#-license)

## 📦 Installation

Two setup paths are supported. Dependencies are declared in `environment.yml` (conda) and `pyproject.toml` (pip).

### Option A: Conda (recommended)

Best for a fresh GPU server: conda installs CUDA-enabled PyTorch in one step.

```bash
git clone <repository-url>
cd ecal-reco-xformer
conda env create -f environment.yml
conda activate ecalxformer
```

Edit `pytorch-cuda` in `environment.yml` if your CUDA version differs. Details: [docs/en/setup.md](docs/en/setup.md#option-a-conda-recommended).

Update an existing environment:

```bash
conda env update -f environment.yml --prune
```

### Option B: pip + pyproject.toml

For an existing virtualenv or editable installs via `pip install -e .`. **Install a CUDA-matched `torch` from [pytorch.org](https://pytorch.org/) first**, then install this project:

```bash
git clone <repository-url>
cd ecal-reco-xformer
python -m venv .venv
source .venv/bin/activate

# Example: CUDA 12.4 (adjust for your server)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -e .
# Optional for tests: pip install -e ".[dev]"
```

Details: [docs/en/setup.md](docs/en/setup.md#option-b-pip--pyprojecttoml).

With either option, run training from `src/` (see Quick Start below).

## 🚀 Quick Start

### 🏋️ Train

```bash
conda activate ecalxformer
cd src
python train.py
```

By default this loads `src/config/config.py`. To use another file:

```bash
python train.py --config /path/to/other_config.py
```

> **Single-GPU only:** run `python train.py` directly; do not use `torchrun` or multi-GPU launchers. See [docs/en/training.md](docs/en/training.md#device-strategy).

### 📊 Evaluate

```bash
cd src
python eval.py --ckpt ../output/run_0001/model.pt
```

## ⚙️ Configuration

The training entry accepts only `--config`. Edit the config file to change epochs, batch size, learning rate, model size, loss, etc.:

```python
# my_config.py
from config import TrainingConfig

config = TrainingConfig()
config.root_dir = "/path/to/root/files"
config.geopath = "/path/to/geometry.root"
config.epochs = 10
config.batch_size = 8
config.d_model = 128
config.spacal_pb_presel = True
```

```bash
python train.py --config /path/to/my_config.py
```

Common environment variables:

```bash
export ECAL_TRANS_ROOT_DIR=/path/to/data
export ECAL_TRANS_GEOPATH=/path/to/geometry.root
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `root_dir` | env or built-in | ROOT file directory |
| `geopath` | env or built-in | Geometry file path |
| `epochs` | `None` | Training epochs; `None` enables auto-stop |
| `batch_size` | `16` | Batch size |
| `grad_accum_steps` | `128` | Gradient accumulation steps |
| `lr` | `3e-4` | Learning rate |
| `d_model` | `128` | Transformer dimension |
| `nhead` | `8` | Number of attention heads |
| `num_layers` | `4` | Number of transformer layers |
| `spacal_pb_presel` | `True` | Enable Spacal Pb preselection |

Full parameter reference: [docs/en/configuration.md](docs/en/configuration.md).

## 📁 Outputs

Each training run creates an incrementing directory under `output/`, e.g. `output/run_0001/`:

```
output/run_0001/
├── model.pt                       # final checkpoint
├── model_best.pt                  # best checkpoint by validation loss
├── training_history.csv
├── loss_per_optimizer_step.csv
├── test_predictions.csv
├── run_summary.log
└── plots/
    ├── metrics/
    ├── test/
    └── splits/{train,val,test}/
```

## 📚 Documentation

| Language | Index | Environment setup |
|----------|-------|-------------------|
| 🇨🇳 中文 | [docs/zh/README.md](docs/zh/README.md) | [docs/zh/setup.md](docs/zh/setup.md) |
| 🇬🇧 English | [docs/en/README.md](docs/en/README.md) | [docs/en/setup.md](docs/en/setup.md) |

## 🗂️ Project Structure

```
ecal-reco-xformer/
├── src/
│   ├── train.py                  # training entry
│   ├── eval.py                   # evaluation entry
│   ├── training/                 # setup / loop / reporting
│   ├── models/                   # ECALTransformer and components
│   ├── data/                     # ROOT dataset, features, presel
│   ├── config/                   # configuration package
│   │   ├── config.py             # default training config (used without --config)
│   │   ├── schema.py             # TrainingConfig class and defaults
│   │   └── constants.py          # physical/algorithm constants
│   ├── logging_utils.py          # structured logging setup
│   ├── plotting/                 # training and evaluation plots
│   ├── loss/                     # loss functions
│   ├── geometry/                 # geometry utilities
│   └── utils/                    # shared utilities
├── docs/
│   ├── zh/                       # Chinese docs
│   └── en/                       # English docs
├── tests/                        # unit tests and smoke-test config
├── environment.yml               # Option A: conda environment
├── pyproject.toml                # Option B: pip / editable install
├── README.md                     # Chinese homepage
├── README.en.md                  # English homepage
```

## 🧪 Running Tests

```bash
conda activate ecalxformer
cd src

# Run all unit tests
python -m pytest ../tests/

# Run a specific file
python -m pytest ../tests/test_core.py

# End-to-end smoke test with tests/test_config.py (2 epochs, small model)
python train.py --config ../tests/test_config.py
```

Unit tests cover: feature construction, collation, model forward pass, all 7 loss functions, config validation, resolution computation, and preselection logic. The smoke test exercises the full training pipeline on real ROOT data.

## 🛠️ Development

To add a new config field:

1. Add the field in `src/config/schema.py`
2. Update `to_dict()` / `from_dict()` / `validate()`
3. Read the field in the training or evaluation pipeline

Conventions:

- Use absolute imports such as `from config import TrainingConfig`
- Keep modules focused on a single responsibility
- Export public APIs via each package's `__init__.py`

## 📄 License

For research use only.
