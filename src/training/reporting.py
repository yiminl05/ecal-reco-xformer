"""Prediction collection, diagnostic plots, logging and output writing."""

from __future__ import annotations

import csv
import logging
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.collate import ecal_collate_fn
from models.model import unwrap_core
from plotting import (
    plot_efficiency_vs_et,
    plot_loss_curves,
    plot_loss_per_optimizer_step,
    plot_memory_per_optimizer_step,
    plot_reco_energy_distribution,
    plot_resolution_distribution,
    plot_resolution_vs_energy,
    plot_resolution_vs_et,
    plot_sigma_per_optimizer_step,
    Plotter,
)
from results import (
    write_extreme_mismatch_events,
    write_loss_per_step_csv,
    write_run_summary,
)
from utils.common import (
    efficiency_plot_tag,
    extract_et_for_efficiency,
    metrics_plots_dir,
    move_batch_to_device,
    split_plots_dir,
    test_plots_dir,
)

logger = logging.getLogger("ecalxformer")


class TeeLogger:
    """Dual-output logger writing to both terminal and a log file."""

    def __init__(self, filepath: Path, mode: str = "a") -> None:
        self.terminal = sys.stdout
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(filepath, mode, buffering=1)

    def write(self, message: str) -> None:
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.log_file.flush()

    def close(self) -> None:
        self.log_file.close()

    def fileno(self) -> int:
        return self.terminal.fileno()

    def isatty(self) -> bool:
        return self.terminal.isatty()

    def readable(self) -> bool:
        return self.terminal.readable()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return self.terminal.seekable()


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Collect true values, predictions, classic baseline and event metadata."""
    model.eval()
    y_true: List[float] = []
    y_pred: List[float] = []
    y_classic: List[float] = []
    metas: List[Dict[str, Any]] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        pred = model(batch["cell_features"], batch["cell_mask"], batch["cls_features"]).squeeze(-1)
        targets = batch["targets"].squeeze(-1)
        classic = batch["cls_features"][:, 0].squeeze(-1)
        y_true.extend(targets.detach().cpu().numpy().tolist())
        y_pred.extend(pred.detach().cpu().numpy().tolist())
        y_classic.extend(classic.detach().cpu().numpy().tolist())
        event_meta = batch.get("event_meta")
        if isinstance(event_meta, list) and len(event_meta) == int(targets.shape[0]):
            metas.extend(m if isinstance(m, dict) else {} for m in event_meta)
        else:
            metas.extend({} for _ in range(int(targets.shape[0])))

    return (
        np.asarray(y_true, dtype=np.float64),
        np.asarray(y_pred, dtype=np.float64),
        np.asarray(y_classic, dtype=np.float64),
        metas,
    )


def collect_evaluation_results(
    model: torch.nn.Module,
    test_loader: DataLoader,
    train_loader: DataLoader,
    device: torch.device,
    *,
    batch_size: int,
    max_cells_cap: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]],
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Collect test, full-train and full-validation predictions."""
    collate = lambda batch: ecal_collate_fn(batch, max_cells_cap=max_cells_cap)
    test_y_true, test_y_pred, test_y_classic, test_metas = collect_predictions(
        model, test_loader, device
    )
    train_loader_full = DataLoader(
        train_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    train_y_true, train_y_pred, train_y_classic, _ = collect_predictions(
        model, train_loader_full, device
    )
    val_loader_full = DataLoader(
        test_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    val_y_true, val_y_pred, val_y_classic, _ = collect_predictions(
        model, val_loader_full, device
    )
    return (
        test_y_true, test_y_pred, test_y_classic, test_metas,
        train_y_true, train_y_pred, train_y_classic,
        val_y_true, val_y_pred, val_y_classic,
    )


def plot_test_diagnostics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_classic: np.ndarray,
    metas: List[Dict[str, Any]],
    out_dir: Path,
    args: Namespace,
    title_prefix: str,
    ) -> None:
    """Create the common test-set summary, resolution and efficiency plots."""
    test_dir = test_plots_dir(out_dir)
    test_dir.mkdir(parents=True, exist_ok=True)

    energy_path = test_dir / "energy_distribution.png"
    plot_reco_energy_distribution(
        y_true,
        y_pred,
        energy_path,
        title=f"{title_prefix}: true vs reco",
    )
    logger.info("Saved energy plot: %s", energy_path)

    res_fig_path = test_dir / "resolution_distribution.png"
    plot_resolution_distribution(
        y_true,
        y_pred,
        res_fig_path,
        title=f"{title_prefix}: resolution distribution",
    )
    logger.info("Saved resolution plot: %s", res_fig_path)

    resolution_dir = test_dir / "resolution"
    resolution_dir.mkdir(parents=True, exist_ok=True)
    et_for_eff = extract_et_for_efficiency(metas, y_classic)

    res_vs_e_path = resolution_dir / "resolution_vs_energy.png"
    plot_resolution_vs_energy(y_true, y_pred, res_vs_e_path, title="")
    logger.info("Saved resolution-vs-E plot: %s", res_vs_e_path)

    res_vs_et_path = resolution_dir / "resolution_vs_et.png"
    plot_resolution_vs_et(
        et_for_eff,
        y_true,
        y_pred,
        res_vs_et_path,
        title="",
        legend_label="Pb",
    )
    logger.info("Saved resolution-vs-Et plot: %s", res_vs_et_path)

    eff_dir = test_dir / "efficiency"
    eff_dir.mkdir(parents=True, exist_ok=True)
    eff_fig_path = eff_dir / "efficiency_vs_et.png"
    plot_efficiency_vs_et(
        et_for_eff,
        y_pred,
        eff_fig_path,
        title_suffix=efficiency_plot_tag(args, out_dir.name),
        legend_label="Transformer Reconstruction",
    )
    logger.info("Saved efficiency plot: %s", eff_fig_path)


def plot_split_diagnostics(
    *,
    out_dir: Path,
    train_y_true: np.ndarray,
    train_y_pred: np.ndarray,
    train_y_classic: np.ndarray,
    val_y_true: np.ndarray,
    val_y_pred: np.ndarray,
    val_y_classic: np.ndarray,
    test_y_true: np.ndarray,
    test_y_pred: np.ndarray,
    test_y_classic: np.ndarray,
) -> None:
    """Create GNN-style diagnostic plots for train, validation and test splits."""
    Plotter(split_plots_dir(out_dir, "train")).plot(
        y_true=train_y_true,
        y_pred=train_y_pred,
        y_classic=train_y_classic,
        stage="train",
    )
    Plotter(split_plots_dir(out_dir, "val")).plot(
        y_true=val_y_true,
        y_pred=val_y_pred,
        y_classic=val_y_classic,
        stage="val",
    )
    Plotter(split_plots_dir(out_dir, "test")).plot(
        y_true=test_y_true,
        y_pred=test_y_pred,
        y_classic=test_y_classic,
        stage="test",
    )


def save_training_outputs(
    *,
    model: torch.nn.Module,
    args: Namespace,
    device: torch.device,
    out_dir: Path,
    train_paths: List[str],
    val_paths: List[str],
    train_events: int,
    val_events: int,
    history: List[Dict[str, float]],
    optimizer_step_records: List[Dict[str, float | int]],
    test_y_true: np.ndarray,
    test_y_pred: np.ndarray,
    test_metas: List[Dict[str, Any]],
    training_wall_seconds: float,
    spacal_pb_presel: bool,
    tee_logger: Optional[TeeLogger],
    best_model_path: Optional[Path] = None,
) -> None:
    """Save checkpoint, CSVs, summary logs and training-monitor plots."""
    metrics_dir = metrics_plots_dir(out_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if optimizer_step_records:
        loss_per_step_csv = out_dir / "loss_per_optimizer_step.csv"
        write_loss_per_step_csv(optimizer_step_records, loss_per_step_csv)
        logger.info("Saved per-step loss CSV: %s", loss_per_step_csv)
        plot_loss_per_optimizer_step(optimizer_step_records, metrics_dir)
        plot_memory_per_optimizer_step(optimizer_step_records, metrics_dir)
        plot_sigma_per_optimizer_step(optimizer_step_records, metrics_dir)
    else:
        loss_per_step_csv = None

    loss_plot_path = plot_loss_curves(history, metrics_dir) if history else None

    checkpoint_path = out_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": unwrap_core(model).state_dict(),
            "args": vars(args),
        },
        checkpoint_path,
    )
    logger.info("Saved checkpoint: %s", checkpoint_path)

    if best_model_path is not None and best_model_path.exists():
        logger.info("Best model (lowest val loss) saved at: %s", best_model_path)

    hist_csv = out_dir / "training_history.csv"
    with hist_csv.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "test_loss"])
        writer.writeheader()
        if history:
            writer.writerows(history)
    logger.info("Saved history: %s", hist_csv)

    extreme_csv = out_dir / "extreme_energy_mismatch_events.csv"
    extreme_counts = write_extreme_mismatch_events(
        test_y_true, test_y_pred, test_metas, extreme_csv
    )

    write_run_summary(
        out_dir=out_dir,
        args=args,
        device=device,
        train_paths=train_paths,
        test_paths=val_paths,
        train_events=train_events,
        val_events=val_events,
        history_csv=hist_csv,
        loss_plot=loss_plot_path,
        training_wall_seconds=training_wall_seconds,
        loss_per_step_csv=loss_per_step_csv,
        extreme_mismatch_csv=extreme_csv,
        extreme_mismatch_counts=extreme_counts,
        spacal_pb_presel=spacal_pb_presel,
    )

    pred_csv = out_dir / "test_predictions.csv"
    with pred_csv.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(["true_sig_flux_eTot", "reco_model", "deltaEoE"])
        for true_val, pred_val in zip(test_y_true.tolist(), test_y_pred.tolist()):
            denom = abs(true_val) if abs(true_val) > 1e-8 else 1e-8
            writer.writerow([true_val, pred_val, (pred_val - true_val) / denom])
    logger.info("Saved predictions: %s", pred_csv)

    mae = float(np.mean(np.abs(test_y_true - test_y_pred)))
    rmse = float(np.sqrt(np.mean((test_y_true - test_y_pred) ** 2)))
    logger.info("Test MAE=%.6f  RMSE=%.6f", mae, rmse)

    if tee_logger is not None:
        tee_logger.close()
        sys.stdout = tee_logger.terminal
