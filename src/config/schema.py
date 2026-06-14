"""Training configuration schema for ECAL reconstruction.

Defines the ``TrainingConfig`` class, generic defaults from ``constants.py``,
and example presets. Machine-specific paths and run hyperparameters belong in
``config.py`` (or another user config file loaded via ``--config``).
"""

import os
from pathlib import Path
from typing import Optional

from .constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_COORD_SCALE,
    DEFAULT_D_MODEL,
    DEFAULT_DROPOUT,
    DEFAULT_GRAD_ACCUM_STEPS,
    DEFAULT_LOSS,
    DEFAULT_LOSS_SCALE,
    DEFAULT_LR,
    DEFAULT_LR_SCHEDULER,
    DEFAULT_LR_SCHEDULER_MIN_LR,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    DEFAULT_NUM_WORKERS,
    DEFAULT_OUTPUT_ACTIVATION,
    DEFAULT_PLATEAU_MIN_DELTA,
    DEFAULT_PLATEAU_PATIENCE,
    DEFAULT_POOL,
    DEFAULT_SEED,
    DEFAULT_TREE_NAME,
    DEFAULT_WEIGHT_DECAY,
)


class TrainingConfig:
    """Configuration class for ECAL transformer training parameters."""
    
    # ============================================================
    # DATA PARAMETERS
    # ============================================================
    
    # Root directory containing *.root files
    # Set via config.py or ECAL_TRANS_ROOT_DIR
    root_dir: str = os.getenv("ECAL_TRANS_ROOT_DIR", "")
    
    # Tree name in ROOT files
    tree: str = DEFAULT_TREE_NAME
    
    # Apply Spacal Pb preselection
    spacal_pb_presel: bool = True

    # Geometry ROOT file used by Spacal Pb preselection
    # Set via config.py or ECAL_TRANS_GEOPATH
    geopath: Optional[str] = os.getenv("ECAL_TRANS_GEOPATH") or None
    
    # ============================================================
    # TRAINING PARAMETERS
    # ============================================================
    
    # Number of training epochs. If None, auto-stop on plateau.
    epochs: Optional[int] = None

    # Safety cap used when epochs is None
    max_epochs: int = DEFAULT_MAX_EPOCHS
    
    # Batch size for training
    batch_size: int = DEFAULT_BATCH_SIZE

    # DataLoader workers
    num_workers: int = DEFAULT_NUM_WORKERS
    
    # Gradient accumulation steps (effective batch size = batch_size * grad_accum_steps)
    grad_accum_steps: int = DEFAULT_GRAD_ACCUM_STEPS

    # Auto-stop controls (used when epochs is None)
    # plateau_patience is counted in optimizer update steps, not epochs.
    plateau_patience: int = DEFAULT_PLATEAU_PATIENCE
    plateau_min_delta: float = DEFAULT_PLATEAU_MIN_DELTA
    
    # Learning rate
    lr: float = DEFAULT_LR
    
    # Weight decay (L2 regularization)
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    
    # Gradient clipping norm (set to 0.0 to disable)
    max_grad_norm: float = 1.0
    
    # Mixed precision training (FP16) - reduces memory usage by ~50%
    use_amp: bool = False
    
    # Evaluate validation loss at every optimizer step 
    eval_per_step: bool = False
    
    # Learning rate warmup steps (0 to disable)
    warmup_steps: int = 0

    # LR scheduler type: "none", "cosine", "plateau"
    lr_scheduler: str = DEFAULT_LR_SCHEDULER

    # Minimum learning rate for cosine annealing scheduler
    lr_scheduler_min_lr: float = DEFAULT_LR_SCHEDULER_MIN_LR

    # Random seed for reproducibility
    seed: int = DEFAULT_SEED
    
    # ============================================================
    # LOSS PARAMETERS
    # ============================================================
    
    # Loss function: "smooth_l1", "mse", "mse_scaled", "mse_rel",
    # "mse_log_rel", "piecewise", or "hybrid"
    loss: str = DEFAULT_LOSS
    
    # Scale factor for scaled/relative loss variants
    loss_scale: float = DEFAULT_LOSS_SCALE
    
    # Huber beta parameter for smooth_l1 loss
    huber_beta: float = 5.0

    # Energy threshold in GeV for piecewise relative-loss transition
    piecewise_e_threshold: float = 10.0

    # Energy threshold in GeV for hybrid relative-loss transition
    hybrid_e_threshold: float = 10.0

    # Smoothness of hybrid loss transition
    hybrid_alpha: float = 0.5
    
    # ============================================================
    # MODEL PARAMETERS
    # ============================================================
    
    # Transformer dimension
    d_model: int = DEFAULT_D_MODEL
    
    # Number of attention heads
    nhead: int = DEFAULT_NHEAD
    
    # Number of transformer layers
    num_layers: int = DEFAULT_NUM_LAYERS
    
    # Dropout rate
    dropout: float = DEFAULT_DROPOUT
    
    # Pooling method: "cls" or "mean"
    pool: str = DEFAULT_POOL
    
    # Maximum number of cells per cluster
    max_cells_cap: int = DEFAULT_MAX_CELLS
    
    # Final activation function: "square", "softplus", "relu", or "identity"
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION
    
    # Coordinate scaling factor for 2D positional encoding
    coord_scale: float = DEFAULT_COORD_SCALE
    
    # ============================================================
    # OUTPUT PARAMETERS
    # ============================================================
    
    # Output directory for training results
    # Supports absolute path, relative path, or environment variables
    out_dir: str = str(Path(__file__).resolve().parents[2] / "output" / "run")
    
    # ============================================================
    # UTILITY METHODS
    # ============================================================
    
    @classmethod
    def resolve_path(cls, path_str: str) -> Path:
        """
        Resolve a path string to a Path object.
        
        Supports:
        - Absolute paths: /path/to/dir
        - Relative paths: ./output or ../data
        - Environment variables: ${HOME}/data or $HOME/data
        
        Args:
            path_str: Path string to resolve
            
        Returns:
            Resolved Path object
        """
        # Expand environment variables
        expanded = os.path.expandvars(os.path.expanduser(path_str))
        
        # Convert to Path and resolve
        return Path(expanded).resolve()
    
    def get_root_dir_path(self) -> Path:
        """Get resolved Path object for root_dir."""
        return self.resolve_path(self.root_dir)
    
    def get_out_dir_path(self) -> Path:
        """Get resolved Path object for out_dir."""
        return self.resolve_path(self.out_dir)

    def get_geopath_path(self) -> Optional[Path]:
        """Get resolved Path object for geopath."""
        if not self.geopath:
            return None
        return self.resolve_path(self.geopath)

    @property
    def gnn_v2_presel(self) -> bool:
        """Backward-compatible alias for older config files."""
        return self.spacal_pb_presel

    @gnn_v2_presel.setter
    def gnn_v2_presel(self, value: bool) -> None:
        self.spacal_pb_presel = bool(value)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            "root_dir": self.root_dir,
            "tree": self.tree,
            "spacal_pb_presel": self.spacal_pb_presel,
            "geopath": self.geopath,
            "epochs": self.epochs,
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "grad_accum_steps": self.grad_accum_steps,
            "plateau_patience": self.plateau_patience,
            "plateau_min_delta": self.plateau_min_delta,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "use_amp": self.use_amp,
            "eval_per_step": self.eval_per_step,
            "warmup_steps": self.warmup_steps,
            "lr_scheduler": self.lr_scheduler,
            "lr_scheduler_min_lr": self.lr_scheduler_min_lr,
            "seed": self.seed,
            "loss": self.loss,
            "loss_scale": self.loss_scale,
            "huber_beta": self.huber_beta,
            "piecewise_e_threshold": self.piecewise_e_threshold,
            "hybrid_e_threshold": self.hybrid_e_threshold,
            "hybrid_alpha": self.hybrid_alpha,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "pool": self.pool,
            "max_cells_cap": self.max_cells_cap,
            "output_activation": self.output_activation,
            "coord_scale": self.coord_scale,
            "out_dir": self.out_dir,
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainingConfig":
        """
        Create configuration from dictionary.
        
        Args:
            config_dict: Dictionary containing configuration parameters
            
        Returns:
            TrainingConfig instance
        """
        config = cls()
        config_dict = dict(config_dict)
        if "gnn_v2_presel" in config_dict and "spacal_pb_presel" not in config_dict:
            config_dict["spacal_pb_presel"] = config_dict.pop("gnn_v2_presel")
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config
    
    def validate(self) -> None:
        """
        Validate configuration parameters.
        
        Raises:
            ValueError: If any parameter is invalid
        """
        # Validate loss type
        valid_losses = [
            "smooth_l1", "mse", "mse_scaled",
            "mse_rel", "mse_log_rel", "piecewise", "hybrid",
        ]
        if self.loss not in valid_losses:
            raise ValueError(f"Invalid loss type: {self.loss}. Must be one of {valid_losses}")
        
        # Validate LR scheduler
        valid_schedulers = ["none", "cosine", "plateau"]
        if self.lr_scheduler not in valid_schedulers:
            raise ValueError(f"Invalid lr_scheduler: {self.lr_scheduler}. Must be one of {valid_schedulers}")
        if self.lr_scheduler_min_lr < 0:
            raise ValueError(f"lr_scheduler_min_lr must be >= 0, got {self.lr_scheduler_min_lr}")

        # Validate pooling method
        valid_pools = ["cls", "mean"]
        if self.pool not in valid_pools:
            raise ValueError(f"Invalid pool type: {self.pool}. Must be one of {valid_pools}")
        
        # Validate output activation
        valid_activations = ["square", "softplus", "relu", "identity"]
        if self.output_activation not in valid_activations:
            raise ValueError(f"Invalid output activation: {self.output_activation}. Must be one of {valid_activations}")
        
        # Validate numeric parameters
        if self.epochs is not None and self.epochs <= 0:
            raise ValueError(f"epochs must be positive when set, got {self.epochs}")
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be positive, got {self.max_epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.plateau_patience < 1:
            raise ValueError(f"plateau_patience must be >= 1, got {self.plateau_patience}")
        if self.plateau_min_delta < 0:
            raise ValueError(f"plateau_min_delta must be >= 0, got {self.plateau_min_delta}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.loss_scale <= 0:
            raise ValueError(f"loss_scale must be positive, got {self.loss_scale}")
        if self.huber_beta <= 0:
            raise ValueError(f"huber_beta must be positive, got {self.huber_beta}")
        if self.piecewise_e_threshold <= 0:
            raise ValueError(
                f"piecewise_e_threshold must be positive, got {self.piecewise_e_threshold}"
            )
        if self.hybrid_e_threshold <= 0:
            raise ValueError(f"hybrid_e_threshold must be positive, got {self.hybrid_e_threshold}")
        if self.hybrid_alpha <= 0:
            raise ValueError(f"hybrid_alpha must be positive, got {self.hybrid_alpha}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.nhead <= 0:
            raise ValueError(f"nhead must be positive, got {self.nhead}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if not 0 <= self.dropout <= 1:
            raise ValueError(f"dropout must be in [0, 1], got {self.dropout}")
        if self.max_cells_cap <= 0:
            raise ValueError(f"max_cells_cap must be positive, got {self.max_cells_cap}")
        if self.max_grad_norm < 0:
            raise ValueError(f"max_grad_norm must be >= 0, got {self.max_grad_norm}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.coord_scale <= 0:
            raise ValueError(f"coord_scale must be positive, got {self.coord_scale}")
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        lines = ["TrainingConfig("]
        for key, value in self.to_dict().items():
            lines.append(f"    {key}={repr(value)},")
        lines.append(")")
        return "\n".join(lines)


# Default configuration instance
default_config = TrainingConfig()


# Example configurations for different use cases
class ExampleConfigs:
    """Example configurations for common training scenarios."""
    
    @staticmethod
    def quick_test() -> TrainingConfig:
        """Quick test configuration with minimal epochs."""
        config = TrainingConfig()
        config.epochs = 1
        config.batch_size = 8
        config.grad_accum_steps = 16
        return config
    
    @staticmethod
    def small_model() -> TrainingConfig:
        """Small model configuration for faster training."""
        config = TrainingConfig()
        config.d_model = 64
        config.nhead = 4
        config.num_layers = 2
        config.max_cells_cap = 256
        return config
    
    @staticmethod
    def large_model() -> TrainingConfig:
        """Large model configuration for better performance."""
        config = TrainingConfig()
        config.d_model = 256
        config.nhead = 8
        config.num_layers = 6
        config.max_cells_cap = 1024
        config.epochs = 10
        return config
    
    @staticmethod
    def high_precision() -> TrainingConfig:
        """High precision configuration with more epochs and smaller learning rate."""
        config = TrainingConfig()
        config.epochs = 20
        config.lr = 1e-4
        config.batch_size = 32
        config.grad_accum_steps = 64
        return config


if __name__ == "__main__":
    # Print default configuration
    print("Default Configuration:")
    print(default_config)
    print()
    
    # Validate default configuration
    try:
        default_config.validate()
        print("Configuration validation: PASSED")
    except ValueError as e:
        print(f"Configuration validation: FAILED - {e}")
    print()
    
    # Show resolved paths
    print(f"Resolved root_dir: {default_config.get_root_dir_path()}")
    print(f"Resolved geopath: {default_config.get_geopath_path()}")
    print(f"Resolved out_dir: {default_config.get_out_dir_path()}")