"""Training and validation loops."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader

from utils.common import move_batch_to_device
from utils.gpu_monitor import gpu_memory_log_fragment, gpu_memory_metrics


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.AdamW,
    loss_fn: torch.nn.Module,
    *,
    grad_accum_steps: int = 1,
    epoch_idx: int = 0,
    optimizer_step_records: List[Dict[str, float | int]] | None = None,
    global_step_counter: List[int] | None = None,
    val_loader: DataLoader | None = None,
    eval_per_step: bool = False,
    auto_stop_mode: bool = False,
    plateau_patience: int = 8,
    plateau_min_delta: float = 1e-4,
    early_stop_state: Dict[str, float | int] | None = None,
    warmup_steps: int = 0,
    lr: float = 3e-4,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: Optional[LRScheduler | ReduceLROnPlateau] = None,
    val_loss_for_scheduler: float | None = None,
) -> Tuple[float, bool]:
    """Train for one epoch with optional gradient accumulation and AMP."""
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    model.train()
    total_loss = 0.0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)

    accumulated_loss = 0.0
    microbatch_count = 0
    accum_step = 0
    should_stop = False
    rel_sum = 0.0
    rel_sq_sum = 0.0
    rel_count = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    def record_step() -> None:
        nonlocal accumulated_loss, microbatch_count, should_stop, rel_sum, rel_sq_sum, rel_count

        mean_loss = accumulated_loss / max(microbatch_count, 1)
        current_step = 0
        if global_step_counter is not None:
            global_step_counter[0] += 1
            current_step = int(global_step_counter[0])

        if auto_stop_mode and early_stop_state is not None:
            best_step_loss = float(early_stop_state.get("best_step_loss", float("inf")))
            best_step_id = int(early_stop_state.get("best_step_id", 0))
            improvement = best_step_loss - mean_loss
            if improvement > float(plateau_min_delta):
                best_step_loss = mean_loss
                best_step_id = current_step
            steps_without_improvement = max(0, current_step - best_step_id)
            early_stop_state["best_step_loss"] = best_step_loss
            early_stop_state["best_step_id"] = best_step_id
            early_stop_state["steps_without_improvement"] = steps_without_improvement
            if steps_without_improvement >= int(plateau_patience):
                should_stop = True
                print(
                    "[auto-stop] Optimizer-step loss plateau reached. "
                    f"Stopping at epoch {epoch_idx + 1}, step {current_step}. "
                    f"best_step_loss={best_step_loss:.6f}, "
                    f"current_step_loss={mean_loss:.6f}, "
                    f"patience_steps={steps_without_improvement}/{plateau_patience}",
                    flush=True,
                )

        if optimizer_step_records is None or global_step_counter is None:
            return

        record: Dict[str, float | int] = {
            "optimizer_step": current_step,
            "epoch": epoch_idx + 1,
            "mean_microbatch_loss": float(mean_loss),
        }
        if rel_count > 0:
            mean_rel = rel_sum / rel_count
            var_rel = max(0.0, rel_sq_sum / rel_count - mean_rel * mean_rel)
            record["train_step_sigma"] = float(np.sqrt(var_rel))

        if eval_per_step and val_loader is not None:
            record["val_loss"] = evaluate_loss(model, val_loader, device, loss_fn)
            model.train()

        record.update(gpu_memory_metrics(device))
        optimizer_step_records.append(record)
        lr_now = float(optimizer.param_groups[0]["lr"])
        log_msg = (
            "[optimizer-step] "
            f"step={int(record['optimizer_step'])} "
            f"epoch={int(record['epoch'])} "
            f"mean_microbatch_loss={float(record['mean_microbatch_loss']):.6f} "
            f"lr={lr_now:.6e}"
        )
        if "train_step_sigma" in record:
            log_msg += f" train_step_sigma={float(record['train_step_sigma']):.6f}"
        if "val_loss" in record:
            log_msg += f" val_loss={float(record['val_loss']):.6f}"
        log_msg += gpu_memory_log_fragment(device)
        print(log_msg, flush=True)

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred = model(batch["cell_features"], batch["cell_mask"], batch["cls_features"])
            loss = loss_fn(pred, batch["targets"])
        scaled_loss = loss / float(grad_accum_steps)
        if amp_enabled and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        pred_det = pred.detach()
        tgt_det = batch["targets"].detach()
        rel = (pred_det - tgt_det) / torch.clamp(tgt_det.abs(), min=1e-8)
        rel_sum += float(rel.sum().item())
        rel_sq_sum += float((rel * rel).sum().item())
        rel_count += int(rel.numel())

        accumulated_loss += float(loss.item())
        microbatch_count += 1
        batch_size = int(batch["targets"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        accum_step += 1

        if accum_step >= grad_accum_steps:
            if warmup_steps > 0 and global_step_counter is not None:
                current_step = global_step_counter[0]
                if current_step < warmup_steps:
                    warmup_ratio = float(current_step + 1) / float(warmup_steps)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr * warmup_ratio

            if amp_enabled and scaler is not None:
                scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if amp_enabled and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record_step()
            if scheduler is not None:
                if isinstance(scheduler, ReduceLROnPlateau):
                    if val_loss_for_scheduler is not None:
                        scheduler.step(val_loss_for_scheduler)
                else:
                    scheduler.step()
            accumulated_loss = 0.0
            microbatch_count = 0
            accum_step = 0
            rel_sum = 0.0
            rel_sq_sum = 0.0
            rel_count = 0
            if should_stop:
                break

    if accum_step > 0:
        scale = float(grad_accum_steps) / float(accum_step)
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)
        if amp_enabled and scaler is not None:
            scaler.unscale_(optimizer)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if amp_enabled and scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        record_step()

    return total_loss / max(total_samples, 1), should_stop


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module,
) -> float:
    """Evaluate loss over a data loader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        pred = model(batch["cell_features"], batch["cell_mask"], batch["cls_features"])
        loss = loss_fn(pred, batch["targets"])
        batch_size = int(batch["targets"].shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)
