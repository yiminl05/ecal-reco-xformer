from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn


@dataclass(frozen=True)
class ECALTransformerOutput:
    pred: torch.Tensor  # (B, 1)


class MLP(nn.Module):
    """Small configurable MLP used as the regression head."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        n_layers: int = 2,
        dropout: float = 0.0,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")

        act: Callable[[], nn.Module]
        if activation == "gelu":
            act = lambda: nn.GELU()
        elif activation == "relu":
            act = lambda: nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        layers: list[nn.Module] = []
        if n_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(act())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SinusoidalPositionalEncoding2D(nn.Module):
    """2D sinusoidal positional encoding for continuous ``(x, y)`` coordinates."""

    def __init__(self, d_model: int, *, coord_scale: float = 1.0) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 4.")
        self.d_model = d_model
        self.coord_scale = float(coord_scale)
        self.n_freq = d_model // 4
        self.register_buffer(
            "freqs",
            torch.exp(
                torch.arange(self.n_freq, dtype=torch.float32)
                * (-math.log(10000.0) / max(self.n_freq - 1, 1))
            ),
            persistent=False,
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        if xy.size(-1) != 2:
            raise ValueError(f"xy last dim must be 2, got {xy.size(-1)}")
        xy = xy * self.coord_scale
        x = xy[..., 0:1]
        y = xy[..., 1:2]
        x_proj = x * self.freqs
        y_proj = y * self.freqs
        x_embed = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        y_embed = torch.cat([torch.sin(y_proj), torch.cos(y_proj)], dim=-1)
        return torch.cat([x_embed, y_embed], dim=-1)


class ECALTransformer(nn.Module):
    """
    Token-based Transformer for LHCb ECAL cluster energy regression.

    Token definition (v2 minimal shared with GNN):
      - Each cell is a token.
      - cell_features columns must follow (energies in GeV):
        [cell_energies_total, cell_energies_front, cell_energies_back,
         rel_cell_x, rel_cell_y, rel_cell_dist, imodx, jmody]
      - cls_features is a single global token:
        [total_energy (GeV), seed_entry_x, seed_entry_y]

    Positional encoding uses (rel_cell_x, rel_cell_y).

    Output:
      - Default regression head uses identity (linear raw head). Use softplus/relu/square
        via output_activation if you want non-negative predictions.
    """

    def __init__(
        self,
        *,
        cell_feature_dim: int,
        cls_feature_dim: int = 3,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_cells: int = 16,
        pool: str = "cls",  # "cls" or "mean"
        coord_scale: float = 1.0,
        rel_x_index: int = 3,
        rel_y_index: int = 4,
        regression_hidden_dim: int | None = None,
        output_activation: str = "identity",  # "square" | "softplus" | "relu" | "identity"
    ) -> None:
        super().__init__()
        if pool not in {"cls", "mean"}:
            msg = "pool must be one of {'cls','mean'}"
            raise ValueError(msg)

        self.pool = pool
        self.max_cells = int(max_cells)
        self.rel_x_index = int(rel_x_index)
        self.rel_y_index = int(rel_y_index)
        self.output_activation = output_activation

        if d_model % nhead != 0:
            msg = f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            raise ValueError(msg)

        if dim_feedforward is None:
            dim_feedforward = 4 * d_model
        if regression_hidden_dim is None:
            regression_hidden_dim = d_model

        self.cell_embed = nn.Linear(cell_feature_dim, d_model)
        self.cls_embed = nn.Linear(cls_feature_dim, d_model)

        self.pos_enc = SinusoidalPositionalEncoding2D(d_model, coord_scale=coord_scale)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.reg_head = MLP(
            d_model,
            regression_hidden_dim,
            1,
            n_layers=2,
            dropout=dropout,
            activation="gelu",
        )
        if output_activation == "square":
            self.out_act = lambda x: x * x
        elif output_activation == "softplus":
            self.out_act: nn.Module = nn.Softplus()
        elif output_activation == "relu":
            self.out_act = nn.ReLU()
        elif output_activation == "identity":
            self.out_act = nn.Identity()
        else:
            raise ValueError(
                f"Unsupported output_activation: {output_activation}. "
                "Use one of {'square','softplus','relu','identity'}."
            )

    def forward(
        self,
        *,
        cell_features: torch.Tensor,  # (B, N, D)
        cell_mask: torch.Tensor,  # (B, N) bool, True=valid
        cls_features: torch.Tensor,  # (B, 3)
    ) -> ECALTransformerOutput:
        if cell_features.ndim != 3:
            raise ValueError("cell_features must be (B, N, D)")

        B, N, _ = cell_features.shape
        if N > self.max_cells:
            raise ValueError("Input N exceeds max_cells; call collate_fn with proper max_cells.")

        # Embed tokens.
        cell_tokens = self.cell_embed(cell_features)  # (B, N, d_model)

        # Positional encoding uses (rel_cell_x, rel_cell_y) columns.
        cell_xy = torch.stack(
            [
                cell_features[..., self.rel_x_index],
                cell_features[..., self.rel_y_index],
            ],
            dim=-1,
        )  # (B, N, 2)
        cell_tokens = cell_tokens + self.pos_enc(cell_xy)

        # CLS/global token.
        cls_token = self.cls_embed(cls_features).unsqueeze(1)  # (B, 1, d_model)
        cls_xy = cls_features[:, 1:3].unsqueeze(1)  # (B, 1, 2) from [seed_entry_x, seed_entry_y]
        cls_token = cls_token + self.pos_enc(cls_xy)

        tokens = torch.cat([cls_token, cell_tokens], dim=1)  # (B, 1+N, d_model)

        key_padding_mask = torch.cat(
            [
                torch.zeros(B, 1, dtype=torch.bool, device=cell_mask.device),
                ~cell_mask,
            ],
            dim=1,
        )  # (B, 1+N)

        enc = self.encoder(tokens, src_key_padding_mask=key_padding_mask)  # (B, 1+N, d_model)

        if self.pool == "cls":
            pooled = enc[:, 0, :]  # (B, d_model)
        else:
            # mean pooling over valid cells, excluding CLS
            valid = cell_mask.unsqueeze(-1).to(enc.dtype)  # (B, N, 1)
            summed = (enc[:, 1:, :] * valid).sum(dim=1)  # (B, d_model)
            denom = valid.sum(dim=1).clamp_min(1.0)
            pooled = summed / denom

        pred = self.reg_head(pooled)  # (B, 1)
        pred = self.out_act(pred)  # enforce non-negative energy by default
        return ECALTransformerOutput(pred=pred)


class PredWrapper(torch.nn.Module):
    """Wrap ``ECALTransformer`` so callers receive the prediction tensor directly."""

    def __init__(self, core: ECALTransformer) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        cell_features: torch.Tensor,
        cell_mask: torch.Tensor,
        cls_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.core(
            cell_features=cell_features,
            cell_mask=cell_mask,
            cls_features=cls_features,
        ).pred


def unwrap_core(model: torch.nn.Module) -> ECALTransformer:
    """Return the wrapped ``ECALTransformer`` instance."""
    if not isinstance(model, PredWrapper):
        raise TypeError("Expected PredWrapper model")
    return model.core

