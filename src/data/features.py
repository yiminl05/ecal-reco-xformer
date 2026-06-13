"""Feature engineering utilities for ECAL cluster data."""

from __future__ import annotations

import numpy as np
import torch

from config.constants import EPSILON


def build_cell_features(
    front_np: np.ndarray,
    back_np: np.ndarray,
    cell_x_np: np.ndarray,
    cell_y_np: np.ndarray,
    imodx_np: np.ndarray,
    jmody_np: np.ndarray,
    seed_entry_x: float,
    seed_entry_y: float,
) -> torch.Tensor:
    """Build cell feature tensor from detector measurements.
    
    Constructs an 8-dimensional feature vector for each cell in the cluster:
    [cell_energy_total, cell_energy_front, cell_energy_back,
     rel_cell_x, rel_cell_y, rel_cell_distance, imodx, jmody]
    
    Args:
        front_np: Front layer energies in GeV, shape (N_cells,)
        back_np: Back layer energies in GeV, shape (N_cells,)
        cell_x_np: Cell x-coordinates, shape (N_cells,)
        cell_y_np: Cell y-coordinates, shape (N_cells,)
        imodx_np: Module x indices, shape (N_cells,)
        jmody_np: Module y indices, shape (N_cells,)
        seed_entry_x: Seed cluster x-coordinate
        seed_entry_y: Seed cluster y-coordinate
    
    Returns:
        Cell features tensor of shape (N_cells, 8) with dtype float32
    
    Example:
        >>> front = np.array([10.5, 12.3])
        >>> back = np.array([5.2, 6.1])
        >>> cell_x = np.array([0.0, 1.5])
        >>> cell_y = np.array([0.0, 2.0])
        >>> imodx = np.array([4, 4])
        >>> jmody = np.array([5, 6])
        >>> features = build_cell_features(front, back, cell_x, cell_y, imodx, jmody, 0.0, 0.0)
        >>> print(features.shape)
        torch.Size([2, 8])
    """
    # Convert to tensors
    front = torch.as_tensor(front_np, dtype=torch.float32)
    back = torch.as_tensor(back_np, dtype=torch.float32)
    cell_etot = front + back
    
    cell_x = torch.as_tensor(cell_x_np, dtype=torch.float32)
    cell_y = torch.as_tensor(cell_y_np, dtype=torch.float32)
    
    # Calculate relative positions
    rel_cell_x = cell_x - seed_entry_x
    rel_cell_y = cell_y - seed_entry_y
    rel_cell_dist = torch.sqrt(rel_cell_x**2 + rel_cell_y**2 + EPSILON)
    
    imodx = torch.as_tensor(imodx_np, dtype=torch.float32)
    jmody = torch.as_tensor(jmody_np, dtype=torch.float32)
    
    # Stack features into columns
    col = lambda v: v.reshape(-1)[:, None]
    cell_features = torch.cat(
        [
            col(cell_etot),
            col(front),
            col(back),
            col(rel_cell_x),
            col(rel_cell_y),
            col(rel_cell_dist),
            col(imodx),
            col(jmody),
        ],
        dim=1,
    )
    
    return cell_features

