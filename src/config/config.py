"""Project training configuration.

This file is loaded by default when ``train.py`` is run without ``--config``.
Edit paths and hyperparameters here for your local run.
"""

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
