"""Common utility functions for ECAL reconstruction transformer."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_RUNTIME_DIR_NAMES = ("logs", "output")


def get_project_root() -> Path:
    """Return repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def ensure_project_runtime_dirs(project_root: Path | None = None) -> None:
    """Create standard local runtime directories if they are missing."""
    root = project_root or get_project_root()
    for name in PROJECT_RUNTIME_DIR_NAMES:
        (root / name).mkdir(parents=True, exist_ok=True)


def get_next_output_dir(base_path: Path) -> Path:
    """Always return a new auto-numbered output directory.

    Example:
      base_path=output/run -> output/run_0001, run_0002, ...

    Args:
        base_path: Base path for output directory (e.g., output/run)

    Returns:
        New auto-numbered directory path
    """
    parent = base_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    prefix = base_path.name
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")

    max_num = 0
    for item in parent.iterdir():
        if not item.is_dir():
            continue
        match = pattern.match(item.name)
        if match:
            max_num = max(max_num, int(match.group(1)))

    return parent / f"{prefix}_{max_num + 1:04d}"


def get_next_output_dir_with_suffix(base_path: Path, suffix: str = "") -> Path:
    """Return a new auto-numbered output directory with optional suffix.

    Example:
      base_path=output/eval, suffix="" -> output/eval_0001, eval_0002, ...
      base_path=output/eval, suffix="_test" -> output/eval_test_0001, eval_test_0002, ...

    Args:
        base_path: Base path for output directory
        suffix: Optional suffix to append before the number

    Returns:
        New auto-numbered directory path with suffix
    """
    if suffix:
        base_path = base_path.parent / f"{base_path.name}{suffix}"
    return get_next_output_dir(base_path)


def ensure_parent_dir(path: Path) -> Path:
    """Ensure the parent directory of the given path exists.

    Args:
        path: File path whose parent directory should exist

    Returns:
        The same path (for chaining)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move batch tensors to a device while preserving metadata."""
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def pick_cuda_index_least_memory_used() -> int:
    """Pick the CUDA device index with the least allocated memory."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    memory_usage = []
    for index in range(torch.cuda.device_count()):
        memory_usage.append((index, torch.cuda.memory_allocated(index)))
    memory_usage.sort(key=lambda item: item[1])
    return memory_usage[0][0]


def device_from_arg(value: str) -> torch.device:
    """Parse a device string: ``auto``, ``cpu``, ``cuda`` or ``cuda:N``."""
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{pick_cuda_index_least_memory_used()}")
        return torch.device("cpu")
    if value == "cpu":
        return torch.device("cpu")
    if value.startswith("cuda"):
        return torch.device(value)
    raise ValueError(f"Invalid device: {value}")


def compute_resolution_sigma(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute the standard deviation of ``(prediction - true) / true``."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length.")

    denom = np.maximum(np.abs(yt), float(eps))
    rel = (yp - yt) / denom
    rel = rel[np.isfinite(rel)]
    if rel.size == 0:
        return 0.0
    return float(np.std(rel))


def extract_et_for_efficiency(
    metas: List[Dict[str, Any]],
    y_classic: np.ndarray,
) -> np.ndarray:
    """Extract transverse energy values used by efficiency plots."""
    if len(metas) != int(y_classic.shape[0]):
        return y_classic.astype(np.float64, copy=False)

    out = np.empty_like(y_classic, dtype=np.float64)
    for i, meta in enumerate(metas):
        if not isinstance(meta, dict):
            out[i] = float(y_classic[i])
            continue
        value = meta.get("sig_flux_et", meta.get("et_flux", meta.get("total_energy_gev", y_classic[i])))
        try:
            out[i] = float(value)
        except Exception:
            out[i] = float(y_classic[i])
    return out


def plots_root(out_dir: Path) -> Path:
    """Root directory for all generated figures."""
    return out_dir / "plots"


def metrics_plots_dir(out_dir: Path) -> Path:
    """Training-wide curves such as loss, resolution-vs-epoch, and GPU memory."""
    return plots_root(out_dir) / "metrics"


def test_plots_dir(out_dir: Path) -> Path:
    """Test-set summary figures such as resolution and efficiency."""
    return plots_root(out_dir) / "test"


def split_plots_dir(out_dir: Path, split: str) -> Path:
    """Detailed diagnostic figures for train/validation/test splits."""
    return plots_root(out_dir) / "splits" / split


def efficiency_plot_tag(args: argparse.Namespace, run_name: str) -> str:
    """Generate a descriptive title tag for efficiency plots."""
    det_tag = "unknown"
    if hasattr(args, "root_dir") and args.root_dir:
        det_tag = Path(str(args.root_dir)).name
    elif hasattr(args, "root") and args.root:
        det_tag = Path(str(args.root)).stem
    return f"{det_tag} - transformer_{run_name}"
