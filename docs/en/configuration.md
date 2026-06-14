# Configuration

This document covers **training parameters** (`TrainingConfig`). For the conda environment and Python dependencies, see [setup.md](setup.md) (`environment.yml`).

Config file roles:

| File | Role |
|------|------|
| `config.py` | Actual run configuration (loaded by default) |
| `schema.py` | `TrainingConfig` class, defaults, and example presets |
| `constants.py` | Physical/algorithm constants and presel cut thresholds |

## How to Configure

Training accepts only `--config`. When omitted, `src/config/config.py` is loaded by default:

```bash
cd src
python train.py
```

To use another config file:

```bash
cd src
python train.py --config /path/to/config.py
```

The config file must export a `config` variable or define a `TrainingConfig` class.

## Default Config

The project default lives at `src/config/config.py`. Edit this file to set `root_dir`, `geopath`, and hyperparameters.

```python
from config import TrainingConfig

config = TrainingConfig()
config.root_dir = "/path/to/root/files"
config.geopath = "/path/to/geometry.root"
config.epochs = 10
config.batch_size = 8
config.d_model = 128
config.spacal_pb_presel = True
```

## Environment Variables

| Variable | Meaning |
|----------|---------|
| `ECAL_TRANS_ROOT_DIR` | Default ROOT training sample directory |
| `ECAL_TRANS_GEOPATH` | Default ECAL geometry ROOT file path |

---

## Training Parameters

Defaults from `src/config/schema.py` and `src/config/constants.py`.

### Data & Samples

| Parameter | Default | Physical Meaning |
|-----------|---------|------------------|
| `root_dir` | env or built-in | Directory of ROOT training/validation files |
| `tree` | `"clusters_matched"` | TTree name for matched clusters |
| `spacal_pb_presel` | `True` | Apply Spacal Pb presel cuts; aligns with GNN baseline |
| `geopath` | env or built-in | ECAL geometry file for module type lookup |
| `num_workers` | `2` | DataLoader worker count |

### Training Schedule

| Parameter | Default | Physical Meaning |
|-----------|---------|------------------|
| `epochs` | `None` | Full passes over training set; `None` enables auto-stop |
| `max_epochs` | `200` | Safety cap for auto-stop |
| `batch_size` | `16` | Clusters per forward pass |
| `grad_accum_steps` | `128` | Gradient accumulation; effective batch = `batch_size × grad_accum_steps` |
| `plateau_patience` | `48` | Optimizer steps without improvement before stopping |
| `plateau_min_delta` | `1e-4` | Minimum loss decrease to count as improvement |
| `lr` | `3e-4` | AdamW learning rate |
| `weight_decay` | `1e-3` | L2 regularization strength |
| `max_grad_norm` | `1.0` | Gradient clipping threshold |
| `warmup_steps` | `0` | LR warmup steps |
| `lr_scheduler` | `"none"` | LR scheduler type: `"none"`, `"cosine"`, `"plateau"` |
| `lr_scheduler_min_lr` | `1e-6` | Minimum LR for cosine annealing |
| `use_amp` | `False` | Enable FP16 mixed precision |
| `eval_per_step` | `False` | Validate after every optimizer step |
| `seed` | `0` | Random seed |

### Loss Functions

All losses compare predicted energy **`pred` (GeV)** to truth **`sig_flux_eTot` (GeV)**.

| Parameter | Default | Physical Meaning |
|-----------|---------|------------------|
| `loss` | `"smooth_l1"` | Loss function type |
| `loss_scale` | `100.0` | Scale for scaled/relative losses |
| `huber_beta` | `5.0` | Smooth L1 transition scale (GeV) |
| `piecewise_e_threshold` | `10.0` | Piecewise loss energy threshold (GeV) |
| `hybrid_e_threshold` | `10.0` | Hybrid loss energy threshold (GeV) |
| `hybrid_alpha` | `0.5` | Hybrid loss transition smoothness |

| `loss` | Meaning |
|--------|---------|
| `smooth_l1` | Quadratic for small errors, linear for large; robust to outliers |
| `mse` | Mean squared error; emphasizes large deviations |
| `mse_scaled` | Scaled MSE |
| `mse_rel` | Relative error MSE |
| `mse_log_rel` | Log-relative error MSE |
| `piecewise` | Absolute error below threshold, relative above |
| `hybrid` | Smooth mix of absolute and relative errors |

### Model Structure

| Parameter | Default | Physical Meaning |
|-----------|---------|------------------|
| `d_model` | `128` | Transformer hidden dimension |
| `nhead` | `8` | Number of attention heads |
| `num_layers` | `4` | Encoder layer count |
| `dropout` | `0.1` | Dropout rate |
| `pool` | `"cls"` | Pooling: `cls` or `mean` |
| `max_cells_cap` | `512` | Max cells per cluster |
| `output_activation` | `"identity"` | Output activation |
| `coord_scale` | `1.0` | Coordinate scale for positional encoding |

### Output

| Parameter | Default | Physical Meaning |
|-----------|---------|------------------|
| `out_dir` | `output/run` | Output root (auto-appends `run_XXXX`) |

---

## Spacal Pb Presel Thresholds (Dataset-Specific)

> **Important**
>
> These cuts are **not universal physical constants**. They are engineering selections for the **current training sample**. **Re-evaluate and adjust** when changing datasets—do not copy defaults blindly.

| Constant | Default | Physical Meaning | When to Change |
|----------|---------|------------------|----------------|
| `VERTEX_Z_THRESHOLD` | `200.0` | Upper bound on signal production vertex z | New vertex distribution |
| `MIN_CELL_ENERGY_GEV` | `5.0` | Minimum cell total energy (GeV) | New energy range or noise level |
| `PITCH_MULTIPLIER` | `1.5` | Neighborhood radius = pitch × factor | Broader/narrower showers |
| `KNN_NEIGHBOR_COUNT` | `15` | Neighbor range around max-E cell | Too much/little cell info kept |
| `REQUIRED_MODULE_TYPE` | `4` | Spacal Pb module type ID | New geometry/region |

Full cut logic: [training.md](training.md).

## Quick Test

The default `src/config/config.py` includes a small smoke-test setup (`epochs=2`, small model).
