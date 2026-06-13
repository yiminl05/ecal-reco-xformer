"""Geometry module for ECAL reconstruction.

This module provides geometry-related utilities extracted from ecal_reconstruction
to avoid external dependencies on ecal-reco-gnn.
"""

from __future__ import annotations

from .geometry import EcalGeometry, ensure_geometry_loaded, get_modtypes_from_pos

__all__ = [
    "EcalGeometry",
    "ensure_geometry_loaded",
    "get_modtypes_from_pos",
]
