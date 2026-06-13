from __future__ import annotations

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

import argparse
import csv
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

    # Reuse training configuration where possible; use reasonable defaults for missing fields.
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
        print("Error: provide either --root or --root-dir", file=sys.stderr)
        return 1

    raw_out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    if not raw_out_dir.is_absolute():
        raw_out_dir = _PROJECT_ROOT / raw_out_dir
    base_out_dir = raw_out_dir.resolve()
    out_dir = get_next_output_dir(base_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}", flush=True)

    device = device_from_arg(args.device)
    if device.type == "cuda":
        print(f"[eval] Mode: single GPU — {device} — {torch.cuda.get_device_name(device)}", flush=True)
    else:
        print(f"[eval] Mode: single device — {device}", flush=True)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        print(f"Error: checkpoint not found: {ckpt_path}", file=sys.stderr)
        return 1

    print(f"[eval] Loading model from: {ckpt_path}", flush=True)
    core, saved_train_args = _load_model_from_ckpt(ckpt_path, device)
    model: torch.nn.Module = PredWrapper(core).to(device)

    cap = int(
        saved_train_args.get("max_cells_cap", saved_train_args.get("max_cells", args.max_cells_cap))
    )
    collate = lambda b: ecal_collate_fn(b, max_cells_cap=cap)

    # Dataset construction: focus only on the test portion for evaluation.
    root_paths: List[str]
    if args.root_dir:
        root_dir = Path(args.root_dir)
        root_paths = sorted(str(p) for p in root_dir.glob("*.root"))
        if len(root_paths) == 0:
            print(f"Error: no *.root found in {root_dir}", file=sys.stderr)
            return 1
        print(f"[eval] Using {len(root_paths)} ROOT files from dir: {root_dir}", flush=True)
    else:
        root_paths = [args.root]
        print(f"[eval] Using 1 ROOT file: {args.root}", flush=True)

    if args.split_by_files and len(root_paths) > 1:
        n_train = max(1, int(len(root_paths) * float(args.train_file_fraction)))
        n_train = min(n_train, len(root_paths) - 1)
        train_paths = root_paths[:n_train]
        test_paths = root_paths[n_train:]
        print(
            f"[eval] File-level split: train files={len(train_paths)}, test files={len(test_paths)}",
            flush=True,
        )
    else:
        test_paths = root_paths
        if args.split_by_files and len(root_paths) <= 1:
            print("[eval] Warning: --split-by-files ignored because file count <= 1", flush=True)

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
        print("Error: evaluation set is empty.", file=sys.stderr)
        return 1

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    print(f"[eval] Evaluating on {len(test_ds)} clusters...", flush=True)
    y_true, y_pred, y_classic, y_meta = collect_predictions(model, test_loader, device)

    # Save CSV: compatible with train_plot style for easy comparison.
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
    print(f"[eval] Saved predictions: {csv_path}", flush=True)

    # Generate plots under a single classified plot tree.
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
    print(f"[eval] Test MAE={mae:.6f}  RMSE={rmse:.6f}", flush=True)

    # Additionally generate GNN eval-style diagnostics (kept together to avoid top-level clutter):
    #   True_energy_hist.png
    #   Predicted_energy_hist.png
    #   Predicted_vs_True_scatter.png
    #   Predicted_vs_True_density.png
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
    print(f"[eval] Saved ROOT output: {out_dir / 'outputs.root'}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

