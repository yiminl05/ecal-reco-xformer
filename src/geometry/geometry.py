"""ECAL Geometry class for handling module positions and types."""

from __future__ import annotations

import numpy as np
import awkward as ak
import uproot
import boost_histogram as bh
from scipy.spatial.transform import Rotation


class EcalGeometry:
    """
    Class to store and manipulate information on ECAL module geometry for
    reconstruction of outputs from spacal-simulation.
    """

    def __init__(
        self,
        infile_path: str,
        z_center: float = 12835.54,
        z_ref: float = 12620.0,
        sicell_size: float = 5.0,
    ) -> None:
        """
        Load the geometry into 2D maps of important quantities, each element
        of the map corresponding to where a module is in the ECAL grid.

        Args:
            infile_path: Root file that has the module and cell histograms
                and modules tree.
            z_center: Where in global z the center of calorimeter is.
            z_ref: Z used for position correction.
            sicell_size: Size of silicon cells.
        """
        self.z_center = z_center
        self.z_ref = z_ref
        with uproot.open(infile_path) as fgeo:
            # Module map histogram for ID numbers by position
            self.hmodmap = fgeo["module_ID_map"].to_boost()
            self.modmap = self.hmodmap.values().astype(int)
            self.nmodx = self.modmap.shape[0]
            self.nmody = self.modmap.shape[1]
            # Array of records with all the xy pairs
            self.all_mod_indices = ak.cartesian(
                {"x": np.arange(self.nmodx), "y": np.arange(self.nmody)}, axis=0
            )

            # Load full arrays of desired values for every module
            modtree = fgeo["modules"]
            key_list = [
                "type", "x", "y", "z", "dx", "dy", "dz",
                "active_area_length", "angle_x", "angle_y",
                "separation_z", "shift_z"
            ]
            amod = modtree.arrays(key_list, library="np")

            # Where the actual module 0 is
            self.mod_zero_index = self.hmodmap.axes.index(amod["x"][0], amod["y"][0])

            # Because modules in module tree are in order we can use numpy slicing
            # with the value in the id map to place each module's number
            # in the right 2D array spot
            self.map_dict = {key: amod[key][self.modmap] for key in key_list}

            # Accounting for module rotation
            # We want a 4D array, the first two axes are the 2D module map.
            # The latter two represent the rotation matrix for each module.
            self.map_dict["rot_matrix"] = Rotation.from_euler(
                "xy",
                np.stack(
                    (
                        self.map_dict["angle_x"].flatten(),
                        self.map_dict["angle_y"].flatten()
                    ),
                    axis=-1
                ),
                degrees=True
            ).as_matrix().reshape((self.nmodx, self.nmody, 3, 3))

            # The module in Geant has empty volumes at front and back
            self.map_dict["front_gap"] = (
                self.map_dict["dz"] - self.map_dict["active_area_length"]
            ) / 2 + self.map_dict["shift_z"]
            self.map_dict["back_gap"] = (
                self.map_dict["dz"] - self.map_dict["active_area_length"]
                - self.map_dict["front_gap"]
            )
            # Compute a vector that points from the midpoint of the module volume
            # to the front face and is normal to its plane
            dist_to_front_face = self.map_dict["dz"] / 2 - self.map_dict["front_gap"]
            vfront_local = np.stack(
                (
                    np.zeros_like(self.modmap),
                    np.zeros_like(self.modmap),
                    -dist_to_front_face
                ),
                axis=-1
            )[:, :, :, np.newaxis]

            # This rotation will mean that "normal" represents a vector in global
            # coordinates pointing from the module center to the module front face
            self.map_dict["normal"] = np.matmul(
                self.map_dict["rot_matrix"], vfront_local
            )
            # Unit vector along normal direction, pointing into the module
            dist_to_front_face_reshaped = dist_to_front_face[:, :, np.newaxis, np.newaxis]
            self.map_dict["normal_dir"] = (
                self.map_dict["normal"] / (-dist_to_front_face_reshaped)
            )

            # Pre-compute arrays for different depths in the module
            self.map_dict["module_volume_center"] = np.stack(
                (
                    self.map_dict["x"],
                    self.map_dict["y"],
                    self.map_dict["z"] + z_center
                ),
                axis=-1
            )[:, :, :, np.newaxis]
            # The module volume center includes empty Geant volumes
            self.map_dict["active_center_depth"] = (
                dist_to_front_face + self.map_dict["shift_z"]
            )
            self.map_dict["module_active_center"] = (
                self.map_dict["module_volume_center"]
                + self.map_dict["normal"]
                * (-self.map_dict["shift_z"])[:, :, np.newaxis, np.newaxis]
                / (dist_to_front_face_reshaped)
            )
            self.map_dict["front_face_center"] = (
                self.map_dict["module_volume_center"] + self.map_dict["normal"]
            )
            self.map_dict["separation_depth"] = (
                self.map_dict["active_center_depth"] + self.map_dict["separation_z"]
            )
            self.map_dict["separation_center"] = (
                self.map_dict["module_volume_center"]
                + self.map_dict["normal"]
                * (-self.map_dict["shift_z"] - self.map_dict["separation_z"])[:, :, np.newaxis, np.newaxis]
                / (dist_to_front_face_reshaped)
            )
            # Silicon layer is offset from the separation center
            self.map_dict["silayer_depth"] = self.map_dict["separation_depth"] - 1.63
            self.map_dict["silayer_center"] = (
                self.map_dict["module_volume_center"]
                + self.map_dict["normal"]
                * (1.63 - self.map_dict["shift_z"] - self.map_dict["separation_z"])[:, :, np.newaxis, np.newaxis]
                / (dist_to_front_face_reshaped)
            )

            # Cell maps
            self.ntypes = np.unique(amod["type"]).size
            ncell_x_bytype = np.zeros(self.ntypes, dtype=int)
            ncell_y_bytype = np.zeros(self.ntypes, dtype=int)
            self.max_ncells = np.max(ncell_x_bytype) * np.max(ncell_y_bytype) * 2
            cell_pitch_bytype = np.zeros(self.ntypes)
            self.cell_maps_front = {
                i: fgeo[f"cell_map_front_{i}"].to_boost()
                for i in range(1, self.ntypes + 1)
            }
            self.cell_maps_back = {
                i: fgeo[f"cell_map_back_{i}"].to_boost()
                for i in range(1, self.ntypes + 1)
            }

            for j in range(self.ntypes):
                ncell_x_bytype[j] = self.cell_maps_front[j + 1].axes.size[0]
                ncell_y_bytype[j] = self.cell_maps_front[j + 1].axes.size[1]
                cell_pitch_bytype[j] = (
                    self.cell_maps_front[j + 1].axes.widths[0][0][0]
                )

            self.map_dict["ncell_x"] = ncell_x_bytype[self.map_dict["type"] - 1]
            self.map_dict["ncell_y"] = ncell_y_bytype[self.map_dict["type"] - 1]
            self.map_dict["ncell_tot"] = (
                self.map_dict["ncell_x"] * self.map_dict["ncell_y"]
            )

            # Cell maps as 2D arrays
            self.map_dict["cellmaps_front"] = [
                [
                    self.cell_maps_front[self.map_dict["type"][ix, iy]].values().astype(int)
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ]
            self.map_dict["cellmaps_back"] = [
                [
                    self.cell_maps_back[self.map_dict["type"][ix, iy]].values().astype(int)
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ]

            # Store cell positions
            self.map_dict["cellpos_x"] = ak.Array([
                [
                    self.cell_maps_front[self.map_dict["type"][ix, iy]].axes.centers[0].flatten()
                    + self.map_dict["x"][ix, iy]
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ])
            self.map_dict["cellpos_y"] = ak.Array([
                [
                    self.cell_maps_front[self.map_dict["type"][ix, iy]].axes.centers[1].flatten()
                    + self.map_dict["y"][ix, iy]
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ])
            # Distance in xy plane from 0, 0 for every cell
            self.map_dict["cellpos_r"] = [
                [
                    np.sqrt(
                        np.add.outer(
                            self.map_dict["cellpos_x"][ix, iy].to_numpy() ** 2,
                            self.map_dict["cellpos_y"][ix, iy].to_numpy() ** 2
                        )
                    )
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ]
            # Approximate sin theta for cells
            self.map_dict["cell_sintheta"] = [
                [
                    np.sin(
                        np.arctan(
                            self.map_dict["cellpos_r"][ix][iy]
                            / (self.map_dict["module_active_center"][ix, iy, 2, 0])
                        )
                    )
                    for iy in range(self.nmody)
                ]
                for ix in range(self.nmodx)
            ]
            # Pitch for each cell type
            self.map_dict["cell_pitch"] = cell_pitch_bytype[self.map_dict["type"] - 1]

            # Maps to help with grabbing neighbor modules and cells
            self.module_neighbor_type = {}
            neighbor_shift = {
                "left": (-1, 0),
                "right": (1, 0),
                "above": (0, 1),
                "below": (0, -1),
                "below left": (-1, -1),
                "above left": (-1, 1),
                "above right": (1, 1),
                "below right": (1, -1),
            }
            for nb, shift in neighbor_shift.items():
                self.module_neighbor_type[nb] = np.full_like(self.modmap, -1, dtype="i")
                for ix in range(self.nmodx):
                    for iy in range(self.nmody):
                        nbx = ix + shift[0]
                        nby = iy + shift[1]
                        if nbx < 0 or nby < 0 or nbx >= self.nmodx or nby >= self.nmody:
                            continue
                        if np.abs(nbx - 31.5) < 2 or np.abs(nby - 25.5) < 2:
                            continue
                        self.module_neighbor_type[nb][ix, iy] = self.map_dict["type"][nbx, nby]

            # Internal map for checking neighbor type that vetos boundaries
            self.modtype_map_extended = np.full(
                (self.modmap.shape[0] + 1, self.modmap.shape[1] + 1), -1, dtype="i"
            )
            self.modtype_map_extended[:-1, :-1] = self.map_dict["type"]
            for ix in range(30, 34):
                for iy in range(24, 28):
                    self.modtype_map_extended[ix, iy] = -1
                    self.map_dict["ncell_tot"][ix, iy] = 0

            # Sintheta to compute rough module-based E_T
            self.map_dict["sintheta"] = np.sin(
                np.arctan(
                    np.sqrt(self.map_dict["x"] ** 2 + self.map_dict["y"] ** 2)
                    / (self.map_dict["module_active_center"][:, :, 2, 0])
                )
            )

            # Silicon layer calculations
            self.map_dict["ncell_Si_x"] = (
                self.map_dict["dx"] / sicell_size
            ).astype(int)
            self.map_dict["ncell_Si_y"] = (
                self.map_dict["dy"] / sicell_size
            ).astype(int)
            self.map_dict["ncell_Si_per_scint_x"] = (
                self.map_dict["ncell_Si_x"] // self.map_dict["ncell_x"]
            )
            self.map_dict["ncell_Si_per_scint_y"] = (
                self.map_dict["ncell_Si_y"] // self.map_dict["ncell_y"]
            )

    def index_in_center(self, imodx: int, imody: int) -> bool:
        """
        Checks if a module x,y index is in the central hole.

        Args:
            imodx: X index of the module.
            imody: Y index of the module.

        Returns:
            True if the module is in the central hole.
        """
        return (self.modmap[imodx, imody] == 0) and not (
            (imodx == self.mod_zero_index[0]) and (imody == self.mod_zero_index[1])
        )

    def nearest_module(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        For an (x, y) position on the ECAL face, return the closest module.

        Args:
            xs: Iterable collection of x positions.
            ys: Iterable collection of y positions.

        Returns:
            Tuple of 1D arrays with the x and y module indices.
        """
        imods = [
            int(self.hmodmap[bh.loc(x), bh.loc(y)].value)
            for x, y in zip(xs, ys)
        ]
        idx_list = [np.argwhere(self.modmap == v) for v in imods]
        for j, idx in enumerate(idx_list):
            if idx.shape[0] > 1:
                for subidx in idx:
                    if not self.index_in_center(subidx[0], subidx[1]):
                        idx_list[j] = subidx[np.newaxis, :]
        idx_array = np.concatenate(idx_list)
        return (idx_array[:, 0], idx_array[:, 1])

    @staticmethod
    def _imod_jmod_int(
        imodx: np.ndarray | int,
        jmody: np.ndarray | int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert indices to integer arrays for numpy advanced indexing.

        Args:
            imodx: X indices.
            jmody: Y indices.

        Returns:
            Tuple of integer arrays.
        """
        if type(imodx).__module__ == "torch" and hasattr(imodx, "detach"):
            imodx = imodx.detach().cpu().numpy()
            jmody = jmody.detach().cpu().numpy()
        else:
            imodx = np.asarray(imodx)
            jmody = np.asarray(jmody)
        return imodx.astype(np.int64, copy=False), jmody.astype(np.int64, copy=False)

    def is_shash_12cm(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are shashlik 12cm type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return self.map_dict["ncell_tot"][imodx, jmody] == 1

    def is_shash_6cm(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are shashlik 6cm type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return self.map_dict["ncell_tot"][imodx, jmody] == 4

    def is_shash_4cm(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are shashlik 4cm type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return self.map_dict["ncell_tot"][imodx, jmody] == 9

    def is_spacal_Pb(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are spacal Pb type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return (
            (self.map_dict["ncell_tot"][imodx, jmody] > 9)
            & (self.map_dict["ncell_tot"][imodx, jmody] < 17)
        )

    def is_spacal_W(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are spacal W type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return (
            (self.map_dict["ncell_tot"][imodx, jmody] > 55)
            & (self.map_dict["ncell_tot"][imodx, jmody] < 65)
        )

    def is_spacal_W_2cm(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are spacal W 2cm type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return (
            (self.map_dict["ncell_tot"][imodx, jmody] > 16)
            & (self.map_dict["ncell_tot"][imodx, jmody] < 37)
        )

    def is_spacal_W_1cm(self, imodx: np.ndarray | int, jmody: np.ndarray | int) -> np.ndarray:
        """Check if modules are spacal W 1cm type."""
        imodx, jmody = self._imod_jmod_int(imodx, jmody)
        return self.map_dict["ncell_tot"][imodx, jmody] > 64


geometries: list[EcalGeometry] = []


def ensure_geometry_loaded(modmappath: str) -> None:
    """Load the ECAL geometry once from the given ROOT file."""
    if not geometries:
        print(f"[ensure_geometry_loaded] Loading geometry from {modmappath}")
        geometries.append(EcalGeometry(modmappath))


def get_modtypes_from_pos(xpos: np.ndarray, ypos: np.ndarray) -> np.ndarray:
    """Get module types from x/y module indices."""
    if not geometries:
        raise RuntimeError(
            "Geometry not loaded. Call ensure_geometry_loaded(modmappath) "
            "before using this function."
        )

    geo = geometries[0]
    shash12 = geo.is_shash_12cm(xpos, ypos)
    shash6 = geo.is_shash_6cm(xpos, ypos)
    shash4 = geo.is_shash_4cm(xpos, ypos)
    spacal_pb = geo.is_spacal_Pb(xpos, ypos)
    spacal_w = geo.is_spacal_W(xpos, ypos)
    spacal_w_fine = geo.is_spacal_W_1cm(xpos, ypos)
    istype = shash12 + shash6 + shash4 + spacal_pb + spacal_w + spacal_w_fine
    moduletype = (
        1 * shash12
        + 2 * shash6
        + 3 * shash4
        + 4 * spacal_pb
        + 5 * spacal_w
        + 6 * spacal_w_fine
    )
    if np.any(istype != 1):
        raise ValueError(f"Multiple module types found for one cell. {istype}")
    return moduletype
