"""Result writing utilities for ECALTransformer training."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("ecalxformer")


def write_run_summary(
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    train_paths: List[str],
    test_paths: List[str],
    train_events: int,
    val_events: int,
    training_wall_seconds: Optional[float] = None,
    history_csv: Optional[Path] = None,
    loss_plot: Optional[Path] = None,
    loss_per_step_csv: Optional[Path] = None,
    extreme_mismatch_csv: Optional[Path] = None,
    extreme_mismatch_counts: Optional[Tuple[int, int]] = None,
    spacal_pb_presel: bool = True,
) -> Path:
    """Write a compact run summary log."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_summary.log"
    lines = [
        "[data]",
        f"root_dir={args.root_dir or ''}",
        f"tree={args.tree}",
        "pattern=*.root (from configured root_dir)",
        f"train_files={len(train_paths)}",
        f"validation_files={len(test_paths)}",
        f"spacal_pb_presel={spacal_pb_presel}",
        "",
        "[dataset]",
        f"train_events={train_events}",
        f"validation_events={val_events}",
        f"fit_events_total={train_events + val_events}",
        "",
        "[training]",
        f"epochs={args.epochs}",
        f"batch_size={args.batch_size}",
        f"num_workers={args.num_workers}",
        f"grad_accum_steps={args.grad_accum_steps}",
        f"lr={args.lr}",
        f"weight_decay={args.weight_decay}",
        f"loss={args.loss}",
        f"loss_scale={args.loss_scale}",
        f"use_amp={args.use_amp}",
        f"seed={args.seed}",
        "",
        "[model]",
        "model_class=ECALTransformer",
        "cell_feature_dim=8",
        "cls_feature_dim=3",
        f"max_cells_cap={args.max_cells_cap}",
        f"sequence_length_model_max={args.max_cells_cap + 1}",
        f"d_model={args.d_model}",
        f"nhead={args.nhead}",
        f"num_layers={args.num_layers}",
        f"dropout={args.dropout}",
        f"pool={args.pool}",
        f"output_activation={args.output_activation}",
        "",
        "[runtime]",
        "mode=single_process",
        f"device={device}",
        f"out_dir={out_dir}",
    ]
    if training_wall_seconds is not None:
        lines.append(f"training_wall_seconds={training_wall_seconds:.6f}")
    if history_csv is not None:
        lines.append(f"training_history_csv={history_csv}")
    if loss_plot is not None:
        lines.append(f"loss_plot={loss_plot}")
    if loss_per_step_csv is not None:
        lines.append(f"loss_per_optimizer_step_csv={loss_per_step_csv}")
    if extreme_mismatch_counts is not None:
        n_under, n_over = extreme_mismatch_counts
        lines.extend(
            [
                "",
                "[extreme_energy_mismatch_test]",
                f"count_reco_lt_one_tenth_true={n_under}",
                f"count_true_lt_one_tenth_reco={n_over}",
            ]
        )
        if extreme_mismatch_csv is not None:
            lines.append(f"extreme_mismatch_events_csv={extreme_mismatch_csv}")

    log_path.write_text("\n".join(lines) + "\n", encoding="ascii")
    logger.info("Saved run summary: %s", log_path)
    return log_path


def write_loss_per_step_csv(records: List[Dict[str, float | int]], path: Path) -> None:
    """Write per-optimizer-step records with optional columns preserved."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    has_val = any("val_loss" in r for r in records)
    has_sigma = any("train_step_sigma" in r for r in records)
    has_val_sigma = any("val_step_sigma" in r for r in records)
    has_mem = any("gpu_mem_alloc_mb" in r for r in records)
    fieldnames = ["optimizer_step", "epoch", "mean_microbatch_loss"]
    if has_val:
        fieldnames.append("val_loss")
    if has_sigma:
        fieldnames.append("train_step_sigma")
    if has_val_sigma:
        fieldnames.append("val_step_sigma")
    if has_mem:
        fieldnames.extend(
            [
                "gpu_mem_alloc_mb",
                "gpu_mem_reserved_mb",
                "gpu_mem_peak_alloc_mb",
                "gpu_mem_peak_reserved_mb",
            ]
        )
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_extreme_mismatch_events(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metas: List[Dict[str, Any]],
    out_csv: Path,
) -> Tuple[int, int]:
    """Write events with prediction/truth mismatches larger than a factor of ten."""
    eps = 1e-8
    n = int(y_true.shape[0])
    if len(metas) != n:
        metas = list(metas) + [{}] * max(0, n - len(metas))
        metas = metas[:n]

    cond_under = (y_true > eps) & (y_pred < y_true * 0.1)
    cond_over = (y_pred > eps) & (y_true < y_pred * 0.1)

    rows: List[Dict[str, Any]] = []
    for i in np.flatnonzero(cond_under):
        idx = int(i)
        row = dict(metas[idx])
        row.update(
            {
                "mismatch_kind": "reco_lt_one_tenth_true",
                "reco_model_GeV": float(y_pred[idx]),
                "ratio_reco_over_true": float(y_pred[idx] / y_true[idx])
                if y_true[idx] != 0
                else float("nan"),
            }
        )
        rows.append(row)
    for i in np.flatnonzero(cond_over):
        idx = int(i)
        row = dict(metas[idx])
        row.update(
            {
                "mismatch_kind": "true_lt_one_tenth_reco",
                "reco_model_GeV": float(y_pred[idx]),
                "ratio_reco_over_true": float(y_pred[idx] / y_true[idx])
                if y_true[idx] != 0
                else float("nan"),
            }
        )
        rows.append(row)

    n_under = int(np.sum(cond_under))
    n_over = int(np.sum(cond_over))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_csv.write_text("mismatch_kind,reco_model_GeV,ratio_reco_over_true\n", encoding="ascii")
        return n_under, n_over

    fieldnames: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with out_csv.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved extreme mismatch listing: %s (%d rows)", out_csv, len(rows))
    return n_under, n_over
