"""Spacal Pb preselection for ECAL ROOT datasets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

import numpy as np

from config.constants import (
    KNN_NEIGHBOR_COUNT,
    MEV_TO_GEV,
    MIN_CELL_ENERGY_GEV,
    PITCH_MULTIPLIER,
    REQUIRED_MODULE_TYPE,
    VERTEX_Z_THRESHOLD,
)


def spacal_pb_presel_mask(
    *,
    front_np: np.ndarray,
    back_np: np.ndarray,
    cell_x_np: np.ndarray,
    cell_y_np: np.ndarray,
    imodx_np: np.ndarray,
    jmody_np: np.ndarray,
    seed_entry_x: float,
    seed_entry_y: float,
    sig_flux_prod_vertex_z: float,
    modtype_fn: Any | None,
) -> np.ndarray | None:
    """Return selected-cell mask; ``None`` means the event is rejected."""
    if float(sig_flux_prod_vertex_z) >= VERTEX_Z_THRESHOLD:
        return None

    etot_gev = front_np + back_np
    mask = etot_gev > MIN_CELL_ENERGY_GEV

    if np.sum(mask) > 1:
        dx = cell_x_np - seed_entry_x
        dy = cell_y_np - seed_entry_y
        dist2 = dx * dx + dy * dy
        i2 = np.argsort(dist2)[:2]
        pitch = float(
            np.sqrt(
                (cell_x_np[i2[0]] - cell_x_np[i2[1]]) ** 2
                + (cell_y_np[i2[0]] - cell_y_np[i2[1]]) ** 2
            )
        )
        radius2 = (PITCH_MULTIPLIER * pitch) ** 2
        near = dist2 <= radius2
        if np.any(near):
            imax = np.argmax(etot_gev[near])
            maxe_x = cell_x_np[near][imax]
            maxe_y = cell_y_np[near][imax]
            seed_dist = np.sqrt((cell_x_np - maxe_x) ** 2 + (cell_y_np - maxe_y) ** 2)
            if len(seed_dist) > 1:
                sortedvals = np.sort(seed_dist)
                thr = sortedvals[min(KNN_NEIGHBOR_COUNT, seed_dist.shape[0] - 1)] - 1e-5
                mask = mask & (seed_dist < thr)

    if modtype_fn is not None:
        modtypes = np.asarray(modtype_fn(imodx_np, jmody_np))
        if np.sum(mask) == 0 or not np.all(modtypes[mask] == REQUIRED_MODULE_TYPE):
            return None

    if np.sum(mask) == 0:
        return None
    return mask


def _event_arrays(ak_module: Any, arr: Dict[str, Any], branches: Any, idx: int) -> Dict[str, Any]:
    return {
        "front_np": ak_module.to_numpy(arr[branches.cell_energies_front][idx]) * MEV_TO_GEV,
        "back_np": ak_module.to_numpy(arr[branches.cell_energies_back][idx]) * MEV_TO_GEV,
        "cell_x_np": ak_module.to_numpy(arr[branches.cell_x][idx]),
        "cell_y_np": ak_module.to_numpy(arr[branches.cell_y][idx]),
        "imodx_np": ak_module.to_numpy(arr[branches.imodx][idx]),
        "jmody_np": ak_module.to_numpy(arr[branches.jmody][idx]),
        "seed_entry_x": float(arr[branches.seed_entry_x][idx]),
        "seed_entry_y": float(arr[branches.seed_entry_y][idx]),
        "sig_flux_prod_vertex_z": float(arr[branches.sig_flux_prod_vertex_z][idx]),
    }


def process_file_for_presel(
    arr: Dict[str, Any],
    n_local: int,
    branches: Any,
    modtype_fn: Any,
) -> np.ndarray:
    """Preselect one in-memory ROOT array."""
    ak_module = __import__("awkward")
    local_valid: List[int] = []
    for local in range(n_local):
        mask = spacal_pb_presel_mask(
            **_event_arrays(ak_module, arr, branches, local),
            modtype_fn=modtype_fn,
        )
        if mask is not None:
            local_valid.append(local)
    return np.asarray(local_valid, dtype=np.int64)


def batch_spacal_pb_presel(
    *,
    ak_module: Any,
    arrays: List[Dict[str, Any]],
    lengths: List[int],
    cum: List[int],
    branches: Any,
    modtype_fn: Any,
    num_workers: int = 0,
) -> np.ndarray:
    """Batch-apply Spacal Pb preselection across one or more files."""
    if num_workers <= 0:
        import os

        num_workers = max(1, min(os.cpu_count() or 4, len(arrays)))

    total_entries = sum(lengths)
    if total_entries < 500 or len(arrays) <= 1 or num_workers <= 1:
        valid_global: List[int] = []
        for file_i, arr in enumerate(arrays):
            base = cum[file_i]
            for local in process_file_for_presel(arr, lengths[file_i], branches, modtype_fn):
                valid_global.append(base + int(local))
        return np.asarray(valid_global, dtype=np.int64)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_file_for_presel, arrays[file_i], lengths[file_i], branches, modtype_fn): file_i
            for file_i in range(len(arrays))
        }
        results: Dict[int, np.ndarray] = {}
        for future in as_completed(futures):
            results[futures[future]] = future.result()

    valid_global: List[int] = []
    for file_i in range(len(arrays)):
        base = cum[file_i]
        valid_global.extend(base + int(local) for local in results[file_i])
    return np.asarray(valid_global, dtype=np.int64)
