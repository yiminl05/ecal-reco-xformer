"""Train ECALTransformer on ROOT tuples and save evaluation artifacts.

Example:
  python train.py --config /path/to/config.py
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch

from config import ExampleConfigs, TrainingConfig, default_config
from logging_utils import get_logger, setup_logging
from plotting import plot_resolution_curve
from training import (
    collect_evaluation_results,
    collect_predictions,
    evaluate_loss,
    setup_training_components,
    train_one_epoch,
)
from training.reporting import (
    TeeLogger,
    plot_split_diagnostics,
    plot_test_diagnostics,
    save_training_outputs,
)
from utils.common import (
    compute_resolution_sigma,
    device_from_arg,
    ensure_project_runtime_dirs,
    get_next_output_dir,
    metrics_plots_dir,
)

logger = get_logger()

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "config" / "config.py"


def _setup_logging(out_dir: Path) -> TeeLogger:
    logs_dir = _PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"training_{out_dir.name}_{timestamp}.log"
    tee_logger = TeeLogger(log_path)
    sys.stdout = tee_logger
    setup_logging(name="ecalxformer", log_file=log_path)
    logger.info("Logging to: %s", log_path)
    return tee_logger


def _prepare_output_directory(args: argparse.Namespace) -> Path:
    raw_out_dir = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    if not raw_out_dir.is_absolute():
        raw_out_dir = _PROJECT_ROOT / raw_out_dir
    out_dir = get_next_output_dir(raw_out_dir.resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", out_dir)
    return out_dir


def _setup_training_environment(args: argparse.Namespace) -> torch.device:
    device = device_from_arg("auto")
    logger.info("Mode: single-process, device=%s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(device))
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    return device


def _execute_training_loop(
    *,
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.AdamW,
    loss_fn: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    scheduler=None,
    out_dir: Path,
) -> tuple[list[dict[str, float]], list[dict[str, float | int]], list[float], list[float], float, Optional[Path]]:
    history: list[dict[str, float]] = []
    optimizer_step_records: list[dict[str, float | int]] = []
    global_step_counter = [0]
    train_resolutions: list[float] = []
    val_resolutions: list[float] = []

    start = time.perf_counter()
    logger.info("Training started at: %s", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    auto_stop_mode = args.epochs is None
    target_epochs = int(args.max_epochs) if auto_stop_mode else int(args.epochs)
    early_stop_state: dict[str, float | int] = {
        "best_step_loss": float("inf"),
        "best_step_id": 0,
        "steps_without_improvement": 0,
    }
    use_amp = bool(getattr(args, "use_amp", False))
    scaler = torch.amp.GradScaler("cuda") if use_amp and device.type == "cuda" else None

    best_val_loss = float("inf")
    best_model_path: Optional[Path] = None

    for epoch in range(target_epochs):
        train_loss, step_plateau_reached = train_one_epoch(
            model,
            train_loader,
            device,
            optimizer,
            loss_fn,
            grad_accum_steps=args.grad_accum_steps,
            epoch_idx=epoch,
            optimizer_step_records=optimizer_step_records,
            global_step_counter=global_step_counter,
            val_loader=val_loader if getattr(args, "eval_per_step", False) else None,
            eval_per_step=getattr(args, "eval_per_step", False),
            auto_stop_mode=auto_stop_mode,
            plateau_patience=int(args.plateau_patience),
            plateau_min_delta=float(args.plateau_min_delta),
            early_stop_state=early_stop_state,
            warmup_steps=int(args.warmup_steps),
            lr=args.lr,
            max_grad_norm=args.max_grad_norm,
            use_amp=use_amp,
            scaler=scaler,
            scheduler=scheduler,
            val_loss_for_scheduler=None,
        )
        val_loss = evaluate_loss(model, val_loader, device, loss_fn)
        history.append({"epoch": float(epoch + 1), "train_loss": train_loss, "test_loss": val_loss})
        epoch_msg = f"{epoch + 1}/auto(max={args.max_epochs})" if auto_stop_mode else f"{epoch + 1}/{args.epochs}"
        print(
            f"epoch {epoch_msg}  train_loss={train_loss:.6f}  test_loss={val_loss:.6f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = out_dir / "model_best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_val_loss": best_val_loss,
                },
                best_model_path,
            )

        train_y_true, train_y_pred, _, _ = collect_predictions(model, train_loader, device)
        val_y_true, val_y_pred, _, _ = collect_predictions(model, val_loader, device)
        train_sigma = compute_resolution_sigma(train_y_true, train_y_pred)
        val_sigma = compute_resolution_sigma(val_y_true, val_y_pred)
        train_resolutions.append(train_sigma)
        val_resolutions.append(val_sigma)
        print(
            f"epoch {epoch_msg}  train_resolution={train_sigma:.4f}  val_resolution={val_sigma:.4f}",
            flush=True,
        )

        if auto_stop_mode and step_plateau_reached:
            break

    return (
        history,
        optimizer_step_records,
        train_resolutions,
        val_resolutions,
        float(time.perf_counter() - start),
        best_model_path,
    )


def run_pipeline(args: argparse.Namespace) -> int:
    """Execute the training pipeline."""
    ensure_project_runtime_dirs(_PROJECT_ROOT)

    if args.grad_accum_steps < 1:
        logger.error("grad_accum_steps must be >= 1 in the config")
        return 1

    device = _setup_training_environment(args)
    out_dir = _prepare_output_directory(args)
    tee_logger = _setup_logging(out_dir)

    try:
        components = setup_training_components(args, device)
    except ValueError as error:
        logger.error(str(error))
        return 1

    logger.info(
        "Dataset summary: train_events=%d, validation_events=%d",
        components.train_events,
        components.val_events,
    )
    logger.info("[train] loss module: %s", components.loss_fn)

    (
        history,
        optimizer_step_records,
        train_resolutions,
        val_resolutions,
        training_wall_seconds,
        best_model_path,
    ) = _execute_training_loop(
        model=components.model,
        train_loader=components.train_loader,
        val_loader=components.val_loader,
        optimizer=components.optimizer,
        loss_fn=components.loss_fn,
        device=device,
        args=args,
        scheduler=components.scheduler,
        out_dir=out_dir,
    )

    logger.info("Training finished at: %s", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    duration_hms = time.strftime("%H:%M:%S", time.gmtime(training_wall_seconds))
    logger.info("Training wall time: %.3f s (%s)", training_wall_seconds, duration_hms)
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        peak_alloc_mb = float(torch.cuda.max_memory_allocated(idx) / (1024.0**2))
        peak_reserved_mb = float(torch.cuda.max_memory_reserved(idx) / (1024.0**2))
        logger.info(
            "Peak training-process GPU memory: alloc=%.1fMB reserved=%.1fMB",
            peak_alloc_mb,
            peak_reserved_mb,
        )

    (
        test_y_true, test_y_pred, test_y_classic, test_metas,
        train_y_true, train_y_pred, train_y_classic,
        val_y_true, val_y_pred, val_y_classic,
    ) = collect_evaluation_results(
        components.model,
        components.val_loader,
        components.train_loader,
        device,
        batch_size=args.batch_size,
        max_cells_cap=args.max_cells_cap,
    )

    plot_test_diagnostics(
        y_true=test_y_true,
        y_pred=test_y_pred,
        y_classic=test_y_classic,
        metas=test_metas,
        out_dir=out_dir,
        args=args,
        title_prefix="ECALTransformer train test set",
    )
    plot_split_diagnostics(
        out_dir=out_dir,
        train_y_true=train_y_true,
        train_y_pred=train_y_pred,
        train_y_classic=train_y_classic,
        val_y_true=val_y_true,
        val_y_pred=val_y_pred,
        val_y_classic=val_y_classic,
        test_y_true=test_y_true,
        test_y_pred=test_y_pred,
        test_y_classic=test_y_classic,
    )
    if train_resolutions and val_resolutions:
        resolution_curve_path = metrics_plots_dir(out_dir) / "resolution_curve.png"
        plot_resolution_curve(
            train_resolutions,
            val_resolutions,
            resolution_curve_path,
            title="Energy Resolution vs Epoch - sig_flux_eTot",
        )
        logger.info("Saved resolution curve: %s", resolution_curve_path)

    save_training_outputs(
        model=components.model,
        args=args,
        device=device,
        out_dir=out_dir,
        train_paths=components.train_paths,
        val_paths=components.val_paths,
        train_events=components.train_events,
        val_events=components.val_events,
        history=history,
        optimizer_step_records=optimizer_step_records,
        test_y_true=test_y_true,
        test_y_pred=test_y_pred,
        test_metas=test_metas,
        training_wall_seconds=training_wall_seconds,
        spacal_pb_presel=components.spacal_pb_presel,
        tee_logger=tee_logger,
        best_model_path=best_model_path,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ECALTransformer and save reconstruction diagnostics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python train.py --config quick_test
  python train.py --config /path/to/config.py
""",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file or example config name. If omitted, uses src/config/config.py when present.",
    )
    return parser


def load_config(config_path: Optional[str] = None) -> TrainingConfig:
    if config_path is None:
        if _DEFAULT_CONFIG_FILE.exists():
            config_path = str(_DEFAULT_CONFIG_FILE)
        else:
            return default_config

    example_configs = ["quick_test", "small_model", "large_model", "high_precision"]
    if config_path in example_configs:
        return getattr(ExampleConfigs, config_path)()

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    spec = importlib.util.spec_from_file_location("user_config", config_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load configuration file: {config_path}")
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)

    if hasattr(config_module, "config"):
        return config_module.config
    if hasattr(config_module, "TrainingConfig"):
        return config_module.TrainingConfig()
    raise ValueError("Configuration file must define a 'config' variable or 'TrainingConfig' class")


def main(argv: List[str] | None = None) -> int:
    parsed_args = build_parser().parse_args(argv)
    config = load_config(parsed_args.config)
    try:
        config.validate()
    except ValueError as error:
        logger.error("Configuration validation failed: %s", error)
        return 1

    print("Training configuration:")
    print(config)
    print()
    return run_pipeline(argparse.Namespace(**config.to_dict()))


if __name__ == "__main__":
    raise SystemExit(main())
