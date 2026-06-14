"""ECALTransformer evaluation script.

A lightweight evaluation script for ECALTransformer, similar to the GNN eval.py.

Features:
- Load trained ECALTransformer from checkpoint
- Perform forward inference only on given ROOT files/directories (no training)
- Calculate metrics such as MAE and RMSE
- Save plots under a classified plot tree:
  - test summaries in plots/test/
  - GNN-style diagnostics in plots/test/diagnostics/
  - CSV: eval_predictions.csv with true/reco/deltaEoE
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.model import ECALTransformer, PredWrapper
from data.collate import ecal_collate_fn
from plotting import Plotter, plot_true_pred_histograms_and_scatter
from data.root_dataset import MultiRootEcalDatasetV2, RootEcalDatasetV2
from training.reporting import collect_predictions, plot_test_diagnostics
from utils import device_from_arg
from utils.common import ensure_project_runtime_dirs, get_next_output_dir, test_plots_dir

logger = logging.getLogger("ecalxformer")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a trained ECALTransformer on ROOT tuples (test-only)."
    )
    p.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint (model.pt).")
    p.add_argument(
        "--root",
        type=str,
        default="",
        help="Single ROOT file path (used if --root-dir not set).",
    )
    p.add_argument(
        "--root-dir",
        type=str,
        default="",
        help="Directory containing many *.root files.",
    )
    p.add_argument(
        "--split-by-files",
        action="store_true",
        help="If set and multiple files are provided, split files into disjoint train/test sets.",
    )
    p.add_argument(
        "--train-file-fraction",
        type=float,
        default=0.8,
        help="When --split-by-files is set, fraction of files used for training (rest for test).",
    )
    p.add_argument("--tree", type=str, default="clusters_matched")
    p.add_argument(
        "--spacal-pb-presel",
        action="store_true",
        dest="spacal_pb_presel",
        help="Apply Spacal Pb preselection: sig_flux_prod_vertex_z<200, min_cellE>5GeV, knn(15), modtype==4.",
    )
    p.add_argument(
        "--gnn-v2-presel",
        action="store_true",
        dest="spacal_pb_presel",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--geopath",
        type=str,
        default="",
        help="Geometry ROOT path used for modtype mapping when --spacal-pb-presel is enabled.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for evaluation (no gradient).",
    )
    p.add_argument(
        "--max-cells-cap",
        type=int,
        default=512,
        help="Fallback if checkpoint has no max_cells_cap (should match training).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="./output/eval",
        help="Base output directory prefix; a new numbered folder is created each run.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto|cpu|cuda|cuda:N (auto = least memory.used).",
    )
    return p


def _load_model_from_ckpt(
    ckpt_path: Path, device: torch.device
) -> Tuple[ECALTransformer, Dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    saved_args: Dict[str, object] = ckpt.get("args", {}) or {}

    max_m = int(saved_args.get("max_cells_cap", saved_args.get("max_cells", 512)))

    model = ECALTransformer(
        cell_feature_dim=8,
        cls_feature_dim=3,
        d_model=int(saved_args.get("d_model", 128)),
        nhead=int(saved_args.get("nhead", 8)),
        num_layers=int(saved_args.get("num_layers", 4)),
        dropout=float(saved_args.get("dropout", 0.1)),
        max_cells=max_m,
        pool=str(saved_args.get("pool", "cls")),
        coord_scale=float(saved_args.get("coord_scale", 1.0)),
        output_activation=str(saved_args.get("output_activation", "identity")),
    )
    model.load_state_dict(state_dict)
    return model, saved_args


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ensure_project_runtime_dirs(_PROJECT_ROOT)

    if not args.root_dir and not args.root:
        logger.error("provide either --root or --root-dir")
        return 1

    raw_out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    if not raw_out_dir.is_absolute():
        raw_out_dir = _PROJECT_ROOT / raw_out_dir
    base_out_dir = raw_out_dir.resolve()
    out_dir = get_next_output_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", out_dir)

    device = device_from_arg(args.device)
    if device.type == "cuda":
        logger.info("[eval] Mode: single GPU — %s — %s", device, torch.cuda.get_device_name(device))
    else:
        logger.info("[eval] Mode: single device — %s", device)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        logger.error("checkpoint not found: %s", ckpt_path)
        return 1

    logger.info("[eval] Loading model from: %s", ckpt_path)
    core, saved_train_args = _load_model_from_ckpt(ckpt_path, device)
    model: torch.nn.Module = PredWrapper(core).to(device)

    cap = int(
        saved_train_args.get("max_cells_cap", saved_train_args.get("max_cells", args.max_cells_cap))
    )
    collate = lambda b: ecal_collate_fn(b, max_cells_cap=cap)

    root_paths: List[str]
    if args.root_dir:
        root_dir = Path(args.root_dir)
        root_paths = sorted(str(p) for p in root_dir.glob("*.root"))
        if len(root_paths) == 0:
            logger.error("no *.root found in %s", root_dir)
            return 1
        logger.info("[eval] Using %d ROOT files from dir: %s", len(root_paths), root_dir)
    else:
        root_paths = [args.root]
        logger.info("[eval] Using 1 ROOT file: %s", args.root)

    if args.split_by_files and len(root_paths) > 1:
        n_train = max(1, int(len(root_paths) * float(args.train_file_fraction)))
        n_train = min(n_train, len(root_paths) - 1)
        train_paths = root_paths[:n_train]
        test_paths = root_paths[n_train:]
        logger.info(
            "[eval] File-level split: train files=%d, test files=%d",
            len(train_paths),
            len(test_paths),
        )
    else:
        test_paths = root_paths
        if args.split_by_files and len(root_paths) <= 1:
            logger.warning("[eval] --split-by-files ignored because file count <= 1")

    def _make_dataset(paths: List[str]) -> RootEcalDatasetV2 | MultiRootEcalDatasetV2:
        if len(paths) == 1:
            return RootEcalDatasetV2(
                root_path=paths[0],
                tree_name=args.tree,
                entry_start=0,
                entry_stop=None,
                spacal_pb_presel=args.spacal_pb_presel,
                geopath=args.geopath if args.geopath else None,
            )
        return MultiRootEcalDatasetV2(
            root_paths=paths,
            tree_name=args.tree,
            entry_start=0,
            entry_stop=None,
            spacal_pb_presel=args.spacal_pb_presel,
            geopath=args.geopath if args.geopath else None,
        )

    test_ds = _make_dataset(test_paths)
    if len(test_ds) == 0:
        logger.error("evaluation set is empty.")
        return 1

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    logger.info("[eval] Evaluating on %d clusters...", len(test_ds))
    y_true, y_pred, y_classic, y_meta = collect_predictions(model, test_loader, device)

    csv_path = out_dir / "eval_predictions.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "true_sig_flux_eTot",
                "reco_model",
                "deltaEoE",
                "seed_entry_x",
                "seed_entry_y",
                "root_path",
                "tree_entry_index",
            ]
        )
        for i, (t, p) in enumerate(zip(y_true.tolist(), y_pred.tolist())):
            denom = abs(t) if abs(t) > 1e-8 else 1e-8
            meta = y_meta[i] if i < len(y_meta) and isinstance(y_meta[i], dict) else {}
            w.writerow(
                [
                    t,
                    p,
                    (p - t) / denom,
                    meta.get("seed_entry_x", ""),
                    meta.get("seed_entry_y", ""),
                    meta.get("root_path", ""),
                    meta.get("tree_entry_index", ""),
                ]
            )
    logger.info("[eval] Saved predictions: %s", csv_path)

    test_plot_dir = test_plots_dir(out_dir)
    test_plot_dir.mkdir(parents=True, exist_ok=True)

    plot_test_diagnostics(
        y_true=y_true,
        y_pred=y_pred,
        y_classic=y_classic,
        metas=y_meta,
        out_dir=out_dir,
        args=args,
        title_prefix="ECALTransformer eval",
    )

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    logger.info("[eval] Test MAE=%.6f  RMSE=%.6f", mae, rmse)

    plot_true_pred_histograms_and_scatter(
        y_true,
        y_pred,
        test_plot_dir / "diagnostics",
        energy_label="GeV",
        target_name="sig_flux_eTot",
    )

    Plotter(out_dir).save_to_root(
        y_true=y_true,
        y_pred=y_pred,
        y_classic=y_classic,
        module_type=4,
    )
    logger.info("[eval] Saved ROOT output: %s", out_dir / "outputs.root")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
