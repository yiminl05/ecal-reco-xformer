"""ROOT-backed PyTorch datasets for ECALTransformer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from torch.utils.data import Dataset

from data.event_io import extract_dataset_item
from data.presel import batch_spacal_pb_presel, process_file_for_presel


@dataclass(frozen=True)
class RootEcalV2Branches:
    """Branch names needed to build v2-minimal Transformer inputs."""

    cell_energies_front: str = "cell_energies_front"
    cell_energies_back: str = "cell_energies_back"
    cell_x: str = "cell_x"
    cell_y: str = "cell_y"
    imodx: str = "imodx"
    jmody: str = "jmody"
    seed_entry_x: str = "sig_flux_entry_x"
    seed_entry_y: str = "sig_flux_entry_y"
    sig_flux_prod_vertex_z: str = "sig_flux_prod_vertex_z"
    total_energy: str = "total_energy"
    target_true_energy: str = "sig_flux_eTot"

    def as_list(self) -> List[str]:
        return [
            self.cell_energies_front,
            self.cell_energies_back,
            self.cell_x,
            self.cell_y,
            self.imodx,
            self.jmody,
            self.seed_entry_x,
            self.seed_entry_y,
            self.sig_flux_prod_vertex_z,
            self.total_energy,
            self.target_true_energy,
        ]


def _load_geometry_modtype_fn(spacal_pb_presel: bool, geopath: str | None) -> Any | None:
    if not spacal_pb_presel:
        return None
    if geopath is None:
        raise ValueError(
            "geopath is required when spacal_pb_presel=True. "
            "Set TrainingConfig.geopath or ECAL_TRANS_GEOPATH."
        )
    from geometry import ensure_geometry_loaded, get_modtypes_from_pos

    resolved_geopath = os.path.expandvars(os.path.expanduser(str(geopath)))
    ensure_geometry_loaded(resolved_geopath)
    return get_modtypes_from_pos


class RootEcalDatasetV2(Dataset):
    """Single ROOT-file dataset for evaluation and small smoke tests."""

    def __init__(
        self,
        *,
        root_path: str,
        tree_name: str = "clusters_matched",
        entry_start: int = 0,
        entry_stop: Optional[int] = None,
        branches: RootEcalV2Branches | None = None,
        spacal_pb_presel: bool = True,
        geopath: str | None = None,
    ) -> None:
        super().__init__()
        self.root_path = str(root_path)
        self.tree_name = str(tree_name)
        self.entry_start = int(entry_start)
        self.entry_stop = entry_stop
        self.branches = branches or RootEcalV2Branches()
        self.spacal_pb_presel = bool(spacal_pb_presel)

        import uproot  # type: ignore

        self._ak = __import__("awkward")
        self._modtype_fn = _load_geometry_modtype_fn(self.spacal_pb_presel, geopath)
        with uproot.open(self.root_path) as f:
            tree = f[self.tree_name]
            self._arr = tree.arrays(
                self.branches.as_list(),
                entry_start=self.entry_start,
                entry_stop=self.entry_stop,
                library="ak",
            )

        self._n = len(self._arr[self.branches.total_energy])
        if self.spacal_pb_presel:
            self._valid_indices = process_file_for_presel(
                self._arr,
                self._n,
                self.branches,
                self._modtype_fn,
            )
            print(
                f"[RootEcalDatasetV2] presel kept {self._valid_indices.size}/{self._n} entries",
                flush=True,
            )
        else:
            self._valid_indices = np.arange(self._n, dtype=np.int64)

        if self._valid_indices.size == 0:
            raise ValueError("Dataset has zero valid entries after preselection.")

    def __len__(self) -> int:
        return int(self._valid_indices.size)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n_valid = int(self._valid_indices.size)
        if idx < 0:
            idx = n_valid + idx
        if idx < 0 or idx >= n_valid:
            raise IndexError(idx)
        raw_idx = int(self._valid_indices[idx])
        return extract_dataset_item(
            ak_module=self._ak,
            arr=self._arr,
            branches=self.branches,
            local_idx=raw_idx,
            entry_start=self.entry_start,
            root_path=self.root_path,
            tree_name=self.tree_name,
            dataset_index=int(idx),
            spacal_pb_presel=self.spacal_pb_presel,
            modtype_fn=self._modtype_fn,
        )


class MultiRootEcalDatasetV2(Dataset):
    """Concatenate multiple ROOT files with a shared tree and branch schema."""

    def __init__(
        self,
        *,
        root_paths: Sequence[str],
        tree_name: str = "clusters_matched",
        entry_start: int = 0,
        entry_stop: Optional[int] = None,
        branches: RootEcalV2Branches | None = None,
        spacal_pb_presel: bool = True,
        geopath: str | None = None,
    ) -> None:
        super().__init__()
        self.root_paths = [str(p) for p in root_paths]
        if not self.root_paths:
            raise ValueError("root_paths is empty")
        self.tree_name = str(tree_name)
        self.entry_start = int(entry_start)
        self.entry_stop = entry_stop
        self.branches = branches or RootEcalV2Branches()
        self.spacal_pb_presel = bool(spacal_pb_presel)

        import uproot  # type: ignore

        self._ak = __import__("awkward")
        self._modtype_fn = _load_geometry_modtype_fn(self.spacal_pb_presel, geopath)
        self._arrays: List[Dict[str, Any]] = []
        self._lengths: List[int] = []
        self._cum: List[int] = [0]

        for i, path in enumerate(self.root_paths):
            if i == 0 or (i + 1) % 10 == 0:
                print(
                    f"[MultiRootEcalDatasetV2] loading {i + 1}/{len(self.root_paths)}: {path}",
                    flush=True,
                )
            with uproot.open(path) as f:
                tree = f[self.tree_name]
                arrays = tree.arrays(
                    self.branches.as_list(),
                    entry_start=self.entry_start,
                    entry_stop=self.entry_stop,
                    library="ak",
                )
            n_entries = len(arrays[self.branches.total_energy])
            self._arrays.append(arrays)
            self._lengths.append(n_entries)
            self._cum.append(self._cum[-1] + n_entries)

        self._n = self._cum[-1]
        if self.spacal_pb_presel:
            self._valid_global_indices = batch_spacal_pb_presel(
                ak_module=self._ak,
                arrays=self._arrays,
                lengths=self._lengths,
                cum=self._cum,
                branches=self.branches,
                modtype_fn=self._modtype_fn,
            )
        else:
            self._valid_global_indices = np.arange(self._n, dtype=np.int64)

        if self._valid_global_indices.size == 0:
            raise ValueError("Dataset has zero valid entries after preselection.")
        print(
            "[MultiRootEcalDatasetV2] ready: "
            f"{len(self.root_paths)} files, raw entries={self._n}, "
            f"valid entries={self._valid_global_indices.size}",
            flush=True,
        )

    def __len__(self) -> int:
        return int(self._valid_global_indices.size)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n_valid = int(self._valid_global_indices.size)
        if idx < 0:
            idx = n_valid + idx
        if idx < 0 or idx >= n_valid:
            raise IndexError(idx)
        raw_global_idx = int(self._valid_global_indices[idx])

        file_i = 0
        for j in range(len(self._cum) - 1):
            if self._cum[j] <= raw_global_idx < self._cum[j + 1]:
                file_i = j
                break
        local_idx = raw_global_idx - self._cum[file_i]
        return extract_dataset_item(
            ak_module=self._ak,
            arr=self._arrays[file_i],
            branches=self.branches,
            local_idx=int(local_idx),
            entry_start=self.entry_start,
            root_path=self.root_paths[file_i],
            tree_name=self.tree_name,
            dataset_index=int(idx),
            spacal_pb_presel=self.spacal_pb_presel,
            modtype_fn=self._modtype_fn,
        )
