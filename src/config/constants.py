"""Physical and algorithmic constants for ECAL reconstruction."""

from __future__ import annotations


# ============================================================
# UNIT CONVERSIONS
# ============================================================

#: Conversion factor from MeV to GeV
MEV_TO_GEV = 1.0e-3

#: Small epsilon value to prevent division by zero
EPSILON = 1e-6

#: Minimum threshold for energy denominators
MIN_ENERGY_DENOM = 1e-8


# ============================================================
# MODEL DEFAULTS
# ============================================================

#: Default maximum number of cells per cluster
DEFAULT_MAX_CELLS = 512

#: Default transformer model dimension
DEFAULT_D_MODEL = 128

#: Default number of attention heads
DEFAULT_NHEAD = 8

#: Default number of transformer layers
DEFAULT_NUM_LAYERS = 4

#: Default dropout rate
DEFAULT_DROPOUT = 0.1

#: Default pooling method ("cls" or "mean")
DEFAULT_POOL = "cls"

#: Default output activation function
DEFAULT_OUTPUT_ACTIVATION = "identity"


# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================

#: Default batch size
DEFAULT_BATCH_SIZE = 16

#: Default gradient accumulation steps
DEFAULT_GRAD_ACCUM_STEPS = 128

#: Default learning rate
DEFAULT_LR = 3e-4

#: Default weight decay (L2 regularization)
DEFAULT_WEIGHT_DECAY = 1e-3

#: Gradient clipping norm
GRADIENT_CLIP_NORM = 1.0

#: Default random seed
DEFAULT_SEED = 0


# ============================================================
# EARLY STOPPING
# ============================================================

#: Default plateau patience (in optimizer steps)
DEFAULT_PLATEAU_PATIENCE = 48

#: Minimum delta for plateau detection
DEFAULT_PLATEAU_MIN_DELTA = 1e-4

#: Maximum epochs safety cap
DEFAULT_MAX_EPOCHS = 200


# ============================================================
# LOSS FUNCTIONS
# ============================================================

#: Default loss function type
DEFAULT_LOSS = "smooth_l1"

#: Scale factor for mse_scaled loss
DEFAULT_LOSS_SCALE = 100.0


# ============================================================
# GNN V2 PRESELECTION PARAMETERS
# ============================================================

#: Vertex z-coordinate threshold for preselection
VERTEX_Z_THRESHOLD = 200.0

#: Minimum cell energy threshold (GeV)
MIN_CELL_ENERGY_GEV = 5.0

#: K-nearest neighbors count for cell selection
KNN_NEIGHBOR_COUNT = 15

#: Pitch multiplier for search radius
PITCH_MULTIPLIER = 1.5

#: Required module type for preselection
REQUIRED_MODULE_TYPE = 4


# ============================================================
# DATA LOADING
# ============================================================

#: Default tree name in ROOT files
DEFAULT_TREE_NAME = "clusters_matched"

#: Default train/validation split ratio
TRAIN_SPLIT_RATIO = 0.8

#: Default number of DataLoader workers
DEFAULT_NUM_WORKERS = 2


# ============================================================
# FEATURE DIMENSIONS
# ============================================================

#: Number of cell feature dimensions
CELL_FEATURE_DIM = 8

#: Number of classification feature dimensions
CLS_FEATURE_DIM = 3

#: Indices for relative x and y coordinates in cell features
REL_X_INDEX = 3
REL_Y_INDEX = 4


# ============================================================
# COORDINATE SCALING
# ============================================================

#: Default coordinate scaling factor for positional encoding
DEFAULT_COORD_SCALE = 1.0

# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

#: Default LR scheduler type ("none", "cosine", "plateau")
DEFAULT_LR_SCHEDULER = "none"

#: Minimum learning rate for cosine annealing
DEFAULT_LR_SCHEDULER_MIN_LR = 1e-6
