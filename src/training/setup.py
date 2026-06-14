"""Set up datasets, loaders, model, optimizer and loss."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, List, Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from data.collate import ecal_collate_fn
from data.root_dataset import MultiRootEcalDatasetV2
from loss.gnn_losses import build_training_loss
from models.model import ECALTransformer, PredWrapper


@dataclass
class TrainingComponents:
    """Container for the objects required by the training pipeline."""

    train_loader: DataLoader
    val_loader: DataLoader
    model: torch.nn.Module
    optimizer: torch.optim.AdamW
    loss_fn: torch.nn.Module
    train_paths: List[str]
    val_paths: List[str]
    train_events: int
    val_events: int
    spacal_pb_presel: bool
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None


def setup_training_components(args: Any, device: torch.device) -> TrainingComponents:
    """Create datasets, loaders, model, optimizer and loss for single-process training."""
    root_dir = Path(os.path.expandvars(os.path.expanduser(args.root_dir))).resolve()
    root_paths = sorted(str(p) for p in root_dir.glob("*.root"))
    if not root_paths:
        raise ValueError(f"No *.root files found in {root_dir}")
    if len(root_paths) < 2:
        raise ValueError("At least two ROOT files are required for file-level train/validation split")

    n_train = max(1, int(len(root_paths) * 0.8))
    n_train = min(n_train, len(root_paths) - 1)
    train_paths = root_paths[:n_train]
    val_paths = root_paths[n_train:]

    spacal_pb_presel = bool(args.spacal_pb_presel)
    train_ds = MultiRootEcalDatasetV2(
        root_paths=train_paths,
        tree_name=args.tree,
        spacal_pb_presel=spacal_pb_presel,
        geopath=args.geopath,
    )
    val_ds = MultiRootEcalDatasetV2(
        root_paths=val_paths,
        tree_name=args.tree,
        spacal_pb_presel=spacal_pb_presel,
        geopath=args.geopath,
    )
    if len(train_ds) == 0:
        raise ValueError("Training set is empty")
    if len(val_ds) == 0:
        raise ValueError("Validation set is empty")

    collate = lambda batch: ecal_collate_fn(batch, max_cells_cap=args.max_cells_cap)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
    )

    core = ECALTransformer(
        cell_feature_dim=8,
        cls_feature_dim=3,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        max_cells=args.max_cells_cap,
        pool=args.pool,
        coord_scale=getattr(args, "coord_scale", 1.0),
        output_activation=args.output_activation,
    )
    model = PredWrapper(core).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    try:
        loss_fn = build_training_loss(args)
    except ValueError as error:
        raise ValueError(f"Failed to build loss function: {error}") from error

    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    lr_scheduler_type = str(getattr(args, "lr_scheduler", "none"))
    if lr_scheduler_type == "cosine":
        steps_per_epoch = max(1, ceil(len(train_ds) / (args.batch_size * args.grad_accum_steps)))
        t_max = max(1, (args.max_epochs if args.epochs is None else args.epochs) * steps_per_epoch)
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(getattr(args, "lr_scheduler_min_lr", 1e-6)),
        )
    elif lr_scheduler_type == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(1, int(getattr(args, "plateau_patience", 48)) // 4),
            min_lr=float(getattr(args, "lr_scheduler_min_lr", 1e-6)),
        )

    return TrainingComponents(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_paths=train_paths,
        val_paths=val_paths,
        train_events=len(train_ds),
        val_events=len(val_ds),
        spacal_pb_presel=spacal_pb_presel,
        scheduler=scheduler,
    )
