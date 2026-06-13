"""Awkward-array event extraction helpers for ROOT datasets."""

from __future__ import annotations

from typing import Any, Dict

import torch

from config.constants import MEV_TO_GEV
from data.features import build_cell_features
from data.presel import spacal_pb_presel_mask


def cluster_meta_dict(
    *,
    root_path: str,
    tree_name: str,
    tree_entry_index: int,
    dataset_index: int,
    sig_flux_prod_vertex_z: float,
    total_energy_gev: float,
    seed_entry_x: float,
    seed_entry_y: float,
    true_sig_flux_eTot_gev: float,
    n_cells: int,
) -> Dict[str, Any]:
    """Per-cluster provenance and scalar inputs for debugging."""
    return {
        "root_path": str(root_path),
        "tree_name": str(tree_name),
        "tree_entry_index": int(tree_entry_index),
        "dataset_index": int(dataset_index),
        "sig_flux_prod_vertex_z": float(sig_flux_prod_vertex_z),
        "total_energy_gev": float(total_energy_gev),
        "seed_entry_x": float(seed_entry_x),
        "seed_entry_y": float(seed_entry_y),
        "true_sig_flux_eTot_gev": float(true_sig_flux_eTot_gev),
        "n_cells": int(n_cells),
    }


def extract_dataset_item(
    *,
    ak_module: Any,
    arr: Any,
    branches: Any,
    local_idx: int,
    entry_start: int,
    root_path: str,
    tree_name: str,
    dataset_index: int,
    spacal_pb_presel: bool,
    modtype_fn: Any | None,
) -> Dict[str, Any]:
    """Extract a single dataset item from an awkward array."""
    b = branches
    front_np = ak_module.to_numpy(arr[b.cell_energies_front][local_idx]) * MEV_TO_GEV
    back_np = ak_module.to_numpy(arr[b.cell_energies_back][local_idx]) * MEV_TO_GEV
    cell_x_np = ak_module.to_numpy(arr[b.cell_x][local_idx])
    cell_y_np = ak_module.to_numpy(arr[b.cell_y][local_idx])
    imodx_np = ak_module.to_numpy(arr[b.imodx][local_idx])
    jmody_np = ak_module.to_numpy(arr[b.jmody][local_idx])
    seed_entry_x = float(arr[b.seed_entry_x][local_idx])
    seed_entry_y = float(arr[b.seed_entry_y][local_idx])

    if spacal_pb_presel:
        mask = spacal_pb_presel_mask(
            front_np=front_np,
            back_np=back_np,
            cell_x_np=cell_x_np,
            cell_y_np=cell_y_np,
            imodx_np=imodx_np,
            jmody_np=jmody_np,
            seed_entry_x=seed_entry_x,
            seed_entry_y=seed_entry_y,
            sig_flux_prod_vertex_z=float(arr[b.sig_flux_prod_vertex_z][local_idx]),
            modtype_fn=modtype_fn,
        )
        if mask is None:
            raise RuntimeError("Unexpected invalid sample encountered after valid-index filtering.")
        front_np = front_np[mask]
        back_np = back_np[mask]
        cell_x_np = cell_x_np[mask]
        cell_y_np = cell_y_np[mask]
        imodx_np = imodx_np[mask]
        jmody_np = jmody_np[mask]

    cell_features = build_cell_features(
        front_np=front_np,
        back_np=back_np,
        cell_x_np=cell_x_np,
        cell_y_np=cell_y_np,
        imodx_np=imodx_np,
        jmody_np=jmody_np,
        seed_entry_x=seed_entry_x,
        seed_entry_y=seed_entry_y,
    )
    total_energy_gev = float(arr[b.total_energy][local_idx]) * MEV_TO_GEV
    cls_features = torch.tensor([total_energy_gev, seed_entry_x, seed_entry_y], dtype=torch.float32)
    target = float(arr[b.target_true_energy][local_idx])
    meta = cluster_meta_dict(
        root_path=root_path,
        tree_name=tree_name,
        tree_entry_index=entry_start + int(local_idx),
        dataset_index=int(dataset_index),
        sig_flux_prod_vertex_z=float(arr[b.sig_flux_prod_vertex_z][local_idx]),
        total_energy_gev=total_energy_gev,
        seed_entry_x=seed_entry_x,
        seed_entry_y=seed_entry_y,
        true_sig_flux_eTot_gev=target,
        n_cells=int(cell_features.shape[0]),
    )
    return {
        "cell_features": cell_features,
        "cls_features": cls_features,
        "target": target,
        "meta": meta,
    }
