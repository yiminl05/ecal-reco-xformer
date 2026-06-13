"""Training loss functions for ECAL energy reconstruction.

This module provides various loss functions used in the ecal-reco-xformer project,
including scaled MSE, relative losses, and hybrid losses.
"""
from __future__ import annotations

import argparse
import torch
import torch.nn as nn
from typing import Any


class MSELossScaled(nn.Module):
    """MSE loss with a scaling factor.
    
    This matches the default loss used in ecal-reco-gnn model_GNNMP_minimal_V2.
    
    Args:
        scale: Scaling factor for the loss (default: 100.0)
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, scale: float = 100.0, reduction: str = "mean") -> None:
        super().__init__()
        self.scale = scale
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction=reduction)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.scale * self.mse(pred, target)
    
    def __repr__(self) -> str:
        return f"MSELossScaled(scale={self.scale})"


class MSELossRelative(nn.Module):
    """MSE loss with relative error weighting.
    
    Loss = mean(((pred - target) / (target + eps))² * scale)
    
    Args:
        scale: Scaling factor for the loss (default: 10.0)
        eps: Small constant to avoid division by zero
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, scale: float = 10.0, eps: float = 1e-6, reduction: str = "mean") -> None:
        super().__init__()
        self.scale = scale
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        rel_error = diff / (target.abs() + self.eps)
        loss = (rel_error ** 2) * self.scale
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # 'none'
            return loss
    
    def __repr__(self) -> str:
        return f"MSELossRelative(scale={self.scale})"


class MSELossLogRelative(nn.Module):
    """MSE loss with log-relative error weighting.
    
    Loss = mean((log(pred/eps + 1) - log(target/eps + 1))² * scale)
    
    Args:
        scale: Scaling factor for the loss (default: 10.0)
        eps: Small constant to avoid log(0)
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(self, scale: float = 10.0, eps: float = 1e-6, reduction: str = "mean") -> None:
        super().__init__()
        self.scale = scale
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_pred = torch.log(pred / self.eps + 1.0)
        log_target = torch.log(target / self.eps + 1.0)
        loss = ((log_pred - log_target) ** 2) * self.scale
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # 'none'
            return loss
    
    def __repr__(self) -> str:
        return f"MSELossLogRelative(scale={self.scale})"


class PiecewiseLoss(nn.Module):
    """Piecewise loss: relative loss for high energy, MSE for low energy.
    
    For target < threshold: use MSE
    For target >= threshold: use relative MSE
    
    Args:
        threshold: Energy threshold in GeV (default: 10.0)
        scale: Scaling factor for relative component
        eps: Small constant to avoid division by zero
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(
        self,
        threshold: float = 10.0,
        scale: float = 10.0,
        eps: float = 1e-6,
        reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.scale = scale
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        
        # MSE component (for low energy)
        mse_loss = diff ** 2
        
        # Relative MSE component (for high energy)
        rel_error = diff / (target.abs() + self.eps)
        rel_loss = (rel_error ** 2) * self.scale
        
        # Piecewise combination
        mask_low = (target.abs() < self.threshold).float()
        loss = mask_low * mse_loss + (1 - mask_low) * rel_loss
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # 'none'
            return loss
    
    def __repr__(self) -> str:
        return f"PiecewiseLoss(threshold={self.threshold}, scale={self.scale})"


class HybridLoss(nn.Module):
    """Hybrid loss with smooth transition between MSE and relative loss.
    
    Uses a sigmoid function to blend between MSE and relative loss based on energy.
    
    Args:
        threshold: Center of transition in GeV (default: 10.0)
        alpha: Sharpness of transition (default: 0.5)
        scale: Scaling factor for relative component
        eps: Small constant to avoid division by zero
        reduction: Reduction method ('mean', 'sum', or 'none')
    """
    
    def __init__(
        self,
        threshold: float = 10.0,
        alpha: float = 0.5,
        scale: float = 10.0,
        eps: float = 1e-6,
        reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.alpha = alpha
        self.scale = scale
        self.eps = eps
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        
        # MSE component
        mse_loss = diff ** 2
        
        # Relative MSE component
        rel_error = diff / (target.abs() + self.eps)
        rel_loss = (rel_error ** 2) * self.scale
        
        # Sigmoid blend weight
        # weight = sigmoid((|target| - threshold) / alpha)
        weight = torch.sigmoid((target.abs() - self.threshold) / self.alpha)
        
        # Hybrid combination
        loss = (1 - weight) * mse_loss + weight * rel_loss
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # 'none'
            return loss
    
    def __repr__(self) -> str:
        return f"HybridLoss(threshold={self.threshold}, alpha={self.alpha}, scale={self.scale})"


def build_training_loss(args: argparse.Namespace) -> nn.Module:
    """Build the training loss module based on command-line arguments.
    
    Args:
        args: Parsed command-line arguments containing loss configuration
        
    Returns:
        Configured loss module
        
    Raises:
        ValueError: If an unknown loss type is specified
    """
    loss_type = getattr(args, "loss", "smooth_l1")

    def _scale(default: float) -> float:
        loss_scale = getattr(args, "loss_scale", None)
        if loss_scale is not None:
            return float(loss_scale)
        return float(getattr(args, "rel_energy_scale", default))
    
    if loss_type == "smooth_l1":
        # Smooth L1 (Huber) loss with beta parameter
        beta = getattr(args, "huber_beta", 5.0)
        return nn.SmoothL1Loss(beta=beta)
    
    elif loss_type == "mse":
        return nn.MSELoss()
    
    elif loss_type == "mse_scaled":
        scale = getattr(args, "loss_scale", 100.0)
        return MSELossScaled(scale=scale)
    
    elif loss_type == "mse_rel":
        scale = _scale(10.0)
        return MSELossRelative(scale=scale)
    
    elif loss_type == "mse_log_rel":
        scale = _scale(10.0)
        return MSELossLogRelative(scale=scale)
    
    elif loss_type == "piecewise":
        threshold = getattr(args, "piecewise_e_threshold", 10.0)
        scale = _scale(10.0)
        return PiecewiseLoss(threshold=threshold, scale=scale)
    
    elif loss_type == "hybrid":
        threshold = getattr(args, "hybrid_e_threshold", 10.0)
        alpha = getattr(args, "hybrid_alpha", 0.5)
        scale = _scale(10.0)
        return HybridLoss(threshold=threshold, alpha=alpha, scale=scale)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
