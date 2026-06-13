from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def plot_loss_curves(history: List[Dict[str, float]], out_dir: Path) -> Optional[Path]:
    """Plot training and validation loss curves."""
    if not history:
        return None

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    test_loss = [float(item["test_loss"]) for item in history]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, test_loss, label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()

    axes[1].semilogy(epochs, train_loss, label="Train")
    axes[1].semilogy(epochs, test_loss, label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss Curve (log scale)")
    axes[1].legend()

    fig.tight_layout()
    plot_path = out_dir / "loss_curve.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path

def plot_loss_per_optimizer_step(
    records: List[Dict[str, float | int]],
    out_dir: Path,
) -> Optional[Path]:
    """Plot loss per optimizer step."""
    if not records:
        return None

    steps = [int(r["optimizer_step"]) for r in records]
    losses = [float(r["mean_microbatch_loss"]) for r in records]
    has_val = any("val_loss" in r for r in records)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(steps, losses, lw=0.8, label="Train", color="blue")
    if has_val:
        val_losses = [float(r.get("val_loss", float("nan"))) for r in records]
        axes[0].plot(steps, val_losses, lw=0.8, label="Validation", color="orange")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Mean batch loss (pre-step)")
    axes[0].set_title("Loss per parameter update")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(steps, losses, lw=0.8, label="Train", color="blue")
    if has_val:
        val_losses = [float(r.get("val_loss", float("nan"))) for r in records]
        axes[1].semilogy(steps, val_losses, lw=0.8, label="Validation", color="orange")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Mean batch loss (log)")
    axes[1].set_title("Loss per update (log scale)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "loss_per_optimizer_step.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path

def plot_memory_per_optimizer_step(
    records: List[Dict[str, float | int]],
    out_dir: Path,
) -> Optional[Path]:
    """Plot GPU memory usage per optimizer step."""
    if not records or not any("gpu_mem_alloc_mb" in r for r in records):
        return None

    steps = [int(r["optimizer_step"]) for r in records]
    alloc = np.asarray([float(r.get("gpu_mem_alloc_mb", np.nan)) for r in records], dtype=np.float64)
    reserved = np.asarray([float(r.get("gpu_mem_reserved_mb", np.nan)) for r in records], dtype=np.float64)
    peak_alloc = np.asarray([float(r.get("gpu_mem_peak_alloc_mb", np.nan)) for r in records], dtype=np.float64)
    peak_reserved = np.asarray([float(r.get("gpu_mem_peak_reserved_mb", np.nan)) for r in records], dtype=np.float64)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    ax.plot(steps, alloc, lw=1.0, color="tab:blue", label="allocated (MB)")
    ax.plot(steps, reserved, lw=1.0, color="tab:orange", label="reserved (MB)")
    ax.plot(steps, peak_alloc, lw=1.0, color="tab:green", ls="--", label="peak allocated (MB)")
    ax.plot(
        steps,
        peak_reserved,
        lw=0.8,
        color="tab:red",
        ls="--",
        marker="*",
        markersize=6,
        markevery=max(1, len(steps) // 50),
        label="peak reserved (MB)",
    )
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("GPU memory (MB)")
    ax.set_title("GPU memory per parameter update")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "gpu_memory_per_optimizer_step.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path

def plot_sigma_per_optimizer_step(
    records: List[Dict[str, float | int]],
    out_dir: Path,
) -> Optional[Path]:
    """Plot train sigma per optimizer step when available."""
    if not records or not any("train_step_sigma" in r for r in records):
        return None

    steps = [int(r["optimizer_step"]) for r in records]
    train_sigma = np.asarray(
        [float(r.get("train_step_sigma", np.nan)) for r in records],
        dtype=np.float64,
    )
    has_val_sigma = any("val_step_sigma" in r for r in records)
    if has_val_sigma:
        val_sigma = np.asarray(
            [float(r.get("val_step_sigma", np.nan)) for r in records],
            dtype=np.float64,
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    ax.plot(steps, train_sigma, lw=0.9, color="tab:purple", label="Train sigma")
    if has_val_sigma:
        ax.plot(steps, val_sigma, lw=0.9, color="tab:green", label="Validation sigma")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel(r"$\sigma((pred-true)/true)$")
    ax.set_title("Resolution sigma per parameter update")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "sigma_per_optimizer_step.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path

def plot_resolution_curve(
    train_sigmas: Sequence[float],
    val_sigmas: Sequence[float],
    out_path: str | Path,
    *,
    title: str = "Energy Resolution vs Epoch",
    figsize: tuple[float, float] = (10.0, 6.0),
) -> Path:
    """
    Plot resolution (sigma of deltaE/E) vs epoch for both training and validation sets.
    Similar to ecal-reco-gnn's resolution_curve.png.
    
    Args:
        train_sigmas: List of sigma values for training set per epoch
        val_sigmas: List of sigma values for validation set per epoch
        out_path: Output file path
        title: Plot title
        figsize: Figure size
    
    Returns:
        Path to saved figure
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    train_sigmas_arr = np.asarray(train_sigmas, dtype=np.float64)
    val_sigmas_arr = np.asarray(val_sigmas, dtype=np.float64)
    
    if len(train_sigmas_arr) != len(val_sigmas_arr):
        raise ValueError("train_sigmas and val_sigmas must have the same length.")
    
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    epochs = list(range(len(train_sigmas_arr)))
    
    fig, ax1 = plt.subplots(figsize=figsize)
    
    # Plot train on left axis
    ax1.plot(epochs, train_sigmas_arr, "b-", label="Train", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel(r"$\sigma(\Delta E / E)$ (Train)", color="b", fontsize=12)
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(True, alpha=0.3)
    
    # Create right axis for validation
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_sigmas_arr, "r-", label="Validation", linewidth=2)
    ax2.set_ylabel(r"$\sigma(\Delta E / E)$ (Validation)", color="r", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="r")
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
    
    ax1.set_title(title, fontsize=14)
    
    # Add current values as text
    if len(train_sigmas_arr) > 0 and len(val_sigmas_arr) > 0:
        textstr = (
            f"Train σ = {train_sigmas_arr[-1]:.4f}\n"
            f"Val σ = {val_sigmas_arr[-1]:.4f}"
        )
        ax1.text(
            0.02,
            0.98,
            textstr,
            transform=ax1.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
