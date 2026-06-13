from __future__ import annotations

from typing import Any, Dict, List

import torch


def ecal_collate_fn(
    batch: List[Dict[str, Any]],
    *,
    max_cells_cap: int = 512,
) -> Dict[str, torch.Tensor]:
    """
    Padding + attention mask for variable-length clusters.

    Each cluster is truncated to at most ``max_cells_cap`` cells. The batch is then
    padded to the maximum *effective* cell count among samples in this batch (no fixed
    global sequence length).

    Each item in ``batch`` must provide:
      - "cell_features": Tensor (n_i, cell_feature_dim)
      - "cls_features": Tensor (3,) = [total_energy, seed_entry_x, seed_entry_y]
      - "target": float or Tensor scalar
    """
    if len(batch) == 0:
        raise ValueError("Empty batch.")

    B = len(batch)
    cell_feature_dim = batch[0]["cell_features"].shape[-1]
    cap = int(max_cells_cap)

    batch_max = 1
    for item in batch:
        n_e = min(int(item["cell_features"].shape[0]), cap)
        batch_max = max(batch_max, n_e)
    pad_len = batch_max

    cell_features = torch.zeros(
        (B, pad_len, cell_feature_dim), dtype=torch.float32
    )
    cell_mask = torch.zeros((B, pad_len), dtype=torch.bool)
    cls_features = torch.zeros((B, 3), dtype=torch.float32)
    targets = torch.zeros((B, 1), dtype=torch.float32)

    for i, item in enumerate(batch):
        x = item["cell_features"].to(torch.float32)
        n = min(x.shape[0], cap)
        if n > 0:
            cell_features[i, :n] = x[:n]
            cell_mask[i, :n] = True

        cls = item["cls_features"].to(torch.float32)
        if cls.shape[-1] != 3:
            raise ValueError(
                "cls_features must be shape (3,) = [total_energy, seed_entry_x, seed_entry_y]"
            )
        cls_features[i] = cls

        t = item["target"]
        if isinstance(t, torch.Tensor):
            t = t.detach().to(torch.float32).view(-1)[0].item() if t.numel() > 0 else 0.0
        targets[i, 0] = float(t)

    out: Dict[str, Any] = {
        "cell_features": cell_features,
        "cell_mask": cell_mask,
        "cls_features": cls_features,
        "targets": targets,
    }
    metas: List[Dict[str, Any]] = []
    for item in batch:
        m = item.get("meta")
        if isinstance(m, dict):
            metas.append(dict(m))
    if metas:
        if len(metas) != B:
            raise ValueError("If any sample has 'meta', all samples in the batch must provide it.")
        out["event_meta"] = metas
    return out

