"""Smoke-test training configuration for quick end-to-end checks.

Usage (from ``src/``)::

    python train.py --config ../tests/test_config.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import TrainingConfig

config = TrainingConfig()
config.root_dir = "/nishome/ym-liu22/disk/ecalWork/samples/baseline_w_minbias_lumi1.5_small"
config.geopath = "/nishome/ym-liu22/disk/ecalWork/samples/OutTrigd_100.root"
config.epochs = 2
config.batch_size = 8
config.grad_accum_steps = 16
config.d_model = 64
config.nhead = 4
config.num_layers = 2
config.max_cells_cap = 256
