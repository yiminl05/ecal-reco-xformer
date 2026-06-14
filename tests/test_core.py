"""Unit tests for core components of ecal-reco-xformer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.collate import ecal_collate_fn
from data.features import build_cell_features
from loss.gnn_losses import (
    MSELossScaled,
    MSELossRelative,
    MSELossLogRelative,
    PiecewiseLoss,
    HybridLoss,
    build_training_loss,
)
from models.model import ECALTransformer, MLP, SinusoidalPositionalEncoding2D


# ============================================================
# Feature Engineering Tests
# ============================================================

class TestBuildCellFeatures:
    """Tests for build_cell_features function."""

    def test_output_shape(self):
        """Should produce (N, 8) tensor for N cells."""
        n_cells = 5
        front = np.random.rand(n_cells)
        back = np.random.rand(n_cells)
        cell_x = np.random.randn(n_cells)
        cell_y = np.random.randn(n_cells)
        imodx = np.ones(n_cells) * 4
        jmody = np.ones(n_cells) * 5

        result = build_cell_features(front, back, cell_x, cell_y, imodx, jmody, 0.0, 0.0)
        assert result.shape == (n_cells, 8)
        assert result.dtype == torch.float32

    def test_column_order(self):
        """Should produce correct column order: etot, front, back, relx, rely, reldist, imodx, jmody."""
        front = np.array([10.0, 20.0])
        back = np.array([5.0, 6.0])
        cell_x = np.array([1.0, 2.0])
        cell_y = np.array([3.0, 4.0])
        imodx = np.array([4, 5])
        jmody = np.array([6, 7])

        result = build_cell_features(front, back, cell_x, cell_y, imodx, jmody, 0.0, 0.0)

        np.testing.assert_array_almost_equal(result[:, 0].numpy(), [15.0, 26.0])  # etot
        np.testing.assert_array_almost_equal(result[:, 1].numpy(), [10.0, 20.0])  # front
        np.testing.assert_array_almost_equal(result[:, 2].numpy(), [5.0, 6.0])  # back
        np.testing.assert_array_almost_equal(result[:, 3].numpy(), [1.0, 2.0])  # rel_x
        np.testing.assert_array_almost_equal(result[:, 4].numpy(), [3.0, 4.0])  # rel_y
        dist1 = np.sqrt(1.0**2 + 3.0**2 + 1e-6)
        dist2 = np.sqrt(2.0**2 + 4.0**2 + 1e-6)
        np.testing.assert_array_almost_equal(result[:, 5].numpy(), [dist1, dist2], decimal=5)
        np.testing.assert_array_almost_equal(result[:, 6].numpy(), [4.0, 5.0])  # imodx
        np.testing.assert_array_almost_equal(result[:, 7].numpy(), [6.0, 7.0])  # jmody

    def test_relative_coordinates(self):
        """Confirm rel_x, rel_y are computed relative to seed entry point."""
        front = np.array([1.0])
        back = np.array([0.5])
        cell_x = np.array([10.0])
        cell_y = np.array([20.0])
        imodx = np.array([1])
        jmody = np.array([1])

        result = build_cell_features(front, back, cell_x, cell_y, imodx, jmody, 5.0, 8.0)
        np.testing.assert_array_almost_equal(result[:, 3].numpy(), [5.0])  # 10 - 5
        np.testing.assert_array_almost_equal(result[:, 4].numpy(), [12.0])  # 20 - 8

    def test_zero_cells(self):
        """Should handle zero cells gracefully (empty output)."""
        empty = np.array([], dtype=np.float64)
        result = build_cell_features(empty, empty, empty, empty, empty, empty, 0.0, 0.0)
        assert result.shape == (0, 8)


# ============================================================
# Collate Function Tests
# ============================================================

class TestEcalCollateFn:
    """Tests for ecal_collate_fn."""

    def test_basic_padding(self):
        """Should pad variable-length clusters to max length in batch."""
        batch = [
            {
                "cell_features": torch.randn(3, 8),
                "cls_features": torch.tensor([10.0, 1.0, 2.0]),
                "target": 5.0,
            },
            {
                "cell_features": torch.randn(5, 8),
                "cls_features": torch.tensor([20.0, 3.0, 4.0]),
                "target": 8.0,
            },
        ]
        result = ecal_collate_fn(batch, max_cells_cap=512)

        assert result["cell_features"].shape == (2, 5, 8)
        assert result["cell_mask"].shape == (2, 5)
        assert result["cls_features"].shape == (2, 3)
        assert result["targets"].shape == (2, 1)

        # Check mask: first sample 3 valid, second 5 valid
        assert result["cell_mask"][0].sum() == 3
        assert result["cell_mask"][1].sum() == 5

    def test_max_cells_cap(self):
        """Should truncate to max_cells_cap."""
        batch = [
            {
                "cell_features": torch.randn(100, 8),
                "cls_features": torch.tensor([10.0, 1.0, 2.0]),
                "target": 5.0,
            },
        ]
        result = ecal_collate_fn(batch, max_cells_cap=50)
        assert result["cell_features"].shape == (1, 50, 8)
        assert result["cell_mask"].sum() == 50

    def test_empty_batch_raises(self):
        """Should raise ValueError on empty batch."""
        with pytest.raises(ValueError, match="Empty batch"):
            ecal_collate_fn([], max_cells_cap=512)

    def test_target_format(self):
        """Should handle both float and Tensor targets."""
        batch = [
            {
                "cell_features": torch.randn(2, 8),
                "cls_features": torch.tensor([1.0, 2.0, 3.0]),
                "target": torch.tensor(7.5),
            },
        ]
        result = ecal_collate_fn(batch, max_cells_cap=512)
        assert result["targets"][0, 0].item() == pytest.approx(7.5)

    def test_cls_features_wrong_shape_raises(self):
        """Should raise if cls_features is not shape (3,)."""
        batch = [
            {
                "cell_features": torch.randn(2, 8),
                "cls_features": torch.tensor([1.0, 2.0]),  # only 2 dims
                "target": 1.0,
            },
        ]
        with pytest.raises(ValueError, match="cls_features must be shape"):
            ecal_collate_fn(batch, max_cells_cap=512)


# ============================================================
# Model Tests
# ============================================================

class TestECALTransformer:
    """Tests for ECALTransformer model."""

    def test_forward_shape(self):
        """Forward pass should return (B, 1) predictions."""
        model = ECALTransformer(
            cell_feature_dim=8,
            cls_feature_dim=3,
            d_model=64,
            nhead=4,
            num_layers=2,
            max_cells=128,
            pool="cls",
        )
        B, N = 4, 10
        cell_features = torch.randn(B, N, 8)
        cell_mask = torch.ones(B, N, dtype=torch.bool)
        cell_mask[0, -2:] = False  # last 2 cells of first sample are padding
        cls_features = torch.randn(B, 3)

        output = model(cell_features=cell_features, cell_mask=cell_mask, cls_features=cls_features)
        assert output.pred.shape == (B, 1)

    def test_pool_mean(self):
        """Mean pooling should also work."""
        model = ECALTransformer(
            cell_feature_dim=8,
            cls_feature_dim=3,
            d_model=64,
            nhead=4,
            num_layers=2,
            max_cells=128,
            pool="mean",
        )
        cell_features = torch.randn(2, 5, 8)
        cell_mask = torch.ones(2, 5, dtype=torch.bool)
        cell_mask[0, 3:] = False
        cls_features = torch.randn(2, 3)

        output = model(cell_features=cell_features, cell_mask=cell_mask, cls_features=cls_features)
        assert output.pred.shape == (2, 1)

    def test_output_activations(self):
        """Test all output activations produce valid outputs."""
        for act in ["identity", "relu", "softplus", "square"]:
            model = ECALTransformer(
                cell_feature_dim=8, d_model=32, nhead=4, num_layers=1,
                max_cells=16, output_activation=act,
            )
            out = model(
                cell_features=torch.randn(1, 3, 8),
                cell_mask=torch.ones(1, 3, dtype=torch.bool),
                cls_features=torch.randn(1, 3),
            )
            assert out.pred.shape == (1, 1)
            assert torch.isfinite(out.pred).all()

    def test_max_cells_exceeded_raises(self):
        """Should raise if input N exceeds max_cells."""
        model = ECALTransformer(
            cell_feature_dim=8, d_model=32, nhead=4, max_cells=10,
        )
        with pytest.raises(ValueError, match="max_cells"):
            model(
                cell_features=torch.randn(1, 15, 8),
                cell_mask=torch.ones(1, 15, dtype=torch.bool),
                cls_features=torch.randn(1, 3),
            )

    def test_invalid_pool_raises(self):
        with pytest.raises(ValueError, match="pool"):
            ECALTransformer(cell_feature_dim=8, d_model=32, nhead=4, pool="invalid")

    def test_d_model_not_divisible_by_nhead_raises(self):
        with pytest.raises(ValueError, match="divisible"):
            ECALTransformer(cell_feature_dim=8, d_model=33, nhead=4)

    def test_deterministic_forward(self):
        """Same input should produce same output (eval mode)."""
        torch.manual_seed(42)
        model = ECALTransformer(
            cell_feature_dim=8, d_model=32, nhead=4, num_layers=1,
            max_cells=16,
        )
        model.eval()
        cf = torch.randn(1, 3, 8)
        cm = torch.ones(1, 3, dtype=torch.bool)
        clf = torch.randn(1, 3)

        out1 = model(cell_features=cf, cell_mask=cm, cls_features=clf)
        out2 = model(cell_features=cf, cell_mask=cm, cls_features=clf)
        assert torch.allclose(out1.pred, out2.pred)


# ============================================================
# Positional Encoding Tests
# ============================================================

class TestPositionalEncoding:
    """Tests for SinusoidalPositionalEncoding2D."""

    def test_output_shape(self):
        pe = SinusoidalPositionalEncoding2D(d_model=64, coord_scale=1.0)
        xy = torch.randn(4, 10, 2)
        out = pe(xy)
        assert out.shape == (4, 10, 64)

    def test_2d_input(self):
        pe = SinusoidalPositionalEncoding2D(d_model=64)
        xy = torch.randn(10, 2)
        out = pe(xy)
        assert out.shape == (10, 64)

    def test_d_model_not_divisible_by_4_raises(self):
        with pytest.raises(ValueError, match="divisible by 4"):
            SinusoidalPositionalEncoding2D(d_model=65)

    def test_wrong_last_dim_raises(self):
        pe = SinusoidalPositionalEncoding2D(d_model=64)
        xy = torch.randn(4, 10, 3)  # last dim should be 2
        with pytest.raises(ValueError, match="last dim must be 2"):
            pe(xy)

    def test_coord_scale_affects_output(self):
        pe1 = SinusoidalPositionalEncoding2D(d_model=64, coord_scale=1.0)
        pe2 = SinusoidalPositionalEncoding2D(d_model=64, coord_scale=10.0)
        xy = torch.randn(2, 5, 2)
        out1 = pe1(xy)
        out2 = pe2(xy)
        # Different coord_scale should produce different encodings
        assert not torch.allclose(out1, out2)


# ============================================================
# MLP Tests
# ============================================================

class TestMLP:
    """Tests for MLP module."""

    def test_output_shape(self):
        mlp = MLP(64, 64, 1, n_layers=2, dropout=0.1)
        x = torch.randn(4, 64)
        out = mlp(x)
        assert out.shape == (4, 1)

    def test_multiple_layers(self):
        mlp = MLP(128, 64, 10, n_layers=3, dropout=0.0, activation="relu")
        x = torch.randn(8, 128)
        out = mlp(x)
        assert out.shape == (8, 10)


# ============================================================
# Loss Function Tests
# ============================================================

class TestLossFunctions:
    """Tests for all loss functions."""

    def setup_method(self):
        self.pred = torch.tensor([[3.0], [5.0], [8.0]])
        self.target = torch.tensor([[2.0], [6.0], [10.0]])

    def test_mse_scaled(self):
        loss_fn = MSELossScaled(scale=100.0)
        loss = loss_fn(self.pred, self.target)
        expected = 100.0 * torch.mean((self.pred - self.target) ** 2)
        assert torch.allclose(loss, expected)

    def test_mse_relative(self):
        loss_fn = MSELossRelative(scale=10.0)
        loss = loss_fn(self.pred, self.target)
        assert loss > 0

    def test_mse_log_relative(self):
        loss_fn = MSELossLogRelative(scale=10.0)
        loss = loss_fn(self.pred, self.target)
        assert loss > 0
        assert torch.isfinite(loss)

    def test_piecewise(self):
        loss_fn = PiecewiseLoss(threshold=10.0, scale=10.0)
        loss = loss_fn(self.pred, self.target)
        assert loss > 0

    def test_hybrid(self):
        loss_fn = HybridLoss(threshold=10.0, alpha=0.5, scale=10.0)
        loss = loss_fn(self.pred, self.target)
        assert loss > 0

    def test_smooth_l1(self):
        loss_fn = torch.nn.SmoothL1Loss(beta=5.0)
        loss = loss_fn(self.pred, self.target)
        assert loss > 0

    def test_build_training_loss_smooth_l1(self):
        import argparse
        args = argparse.Namespace(loss="smooth_l1", huber_beta=5.0)
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, torch.nn.SmoothL1Loss)

    def test_build_training_loss_mse(self):
        import argparse
        args = argparse.Namespace(loss="mse")
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, torch.nn.MSELoss)

    def test_build_training_loss_mse_scaled(self):
        import argparse
        args = argparse.Namespace(loss="mse_scaled", loss_scale=100.0)
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, MSELossScaled)

    def test_build_training_loss_mse_rel(self):
        import argparse
        args = argparse.Namespace(loss="mse_rel", rel_energy_scale=10.0)
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, MSELossRelative)

    def test_build_training_loss_mse_rel_uses_loss_scale(self):
        import argparse
        args = argparse.Namespace(loss="mse_rel", loss_scale=25.0)
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, MSELossRelative)
        assert loss_fn.scale == pytest.approx(25.0)

    def test_build_training_loss_piecewise_uses_configurable_params(self):
        import argparse
        args = argparse.Namespace(loss="piecewise", loss_scale=7.0, piecewise_e_threshold=12.0)
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, PiecewiseLoss)
        assert loss_fn.scale == pytest.approx(7.0)
        assert loss_fn.threshold == pytest.approx(12.0)

    def test_build_training_loss_hybrid_uses_configurable_params(self):
        import argparse
        args = argparse.Namespace(
            loss="hybrid",
            loss_scale=9.0,
            hybrid_e_threshold=15.0,
            hybrid_alpha=0.25,
        )
        loss_fn = build_training_loss(args)
        assert isinstance(loss_fn, HybridLoss)
        assert loss_fn.scale == pytest.approx(9.0)
        assert loss_fn.threshold == pytest.approx(15.0)
        assert loss_fn.alpha == pytest.approx(0.25)

    def test_build_training_loss_invalid(self):
        import argparse
        args = argparse.Namespace(loss="invalid")
        with pytest.raises(ValueError, match="Unknown loss type"):
            build_training_loss(args)


# ============================================================
# Configuration Validation Tests
# ============================================================

class TestTrainingConfig:
    """Tests for TrainingConfig validation."""

    def test_default_config_validates(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.validate()  # should not raise

    def test_invalid_loss_raises(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.loss = "invalid_loss"
        with pytest.raises(ValueError, match="Invalid loss type"):
            config.validate()

    def test_invalid_pool_raises(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.pool = "attention"
        with pytest.raises(ValueError, match="Invalid pool type"):
            config.validate()

    def test_negative_batch_size_raises(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.batch_size = 0
        with pytest.raises(ValueError, match="batch_size"):
            config.validate()

    def test_negative_coord_scale_raises(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.coord_scale = -1.0
        with pytest.raises(ValueError, match="coord_scale"):
            config.validate()

    def test_all_valid_loss_types(self):
        from config import TrainingConfig
        valid_losses = ["smooth_l1", "mse", "mse_scaled", "mse_rel", "mse_log_rel", "piecewise", "hybrid"]
        for loss_type in valid_losses:
            config = TrainingConfig()
            config.loss = loss_type
            config.validate()  # should not raise

    def test_to_dict_roundtrip(self):
        from config import TrainingConfig
        config = TrainingConfig()
        config.d_model = 256
        config.nhead = 8
        config.loss = "mse_rel"
        config.eval_per_step = True
        config.piecewise_e_threshold = 12.0
        config.hybrid_e_threshold = 15.0
        config.hybrid_alpha = 0.25

        d = config.to_dict()
        restored = TrainingConfig.from_dict(d)
        assert restored.d_model == 256
        assert restored.nhead == 8
        assert restored.loss == "mse_rel"
        assert restored.eval_per_step is True
        assert restored.piecewise_e_threshold == 12.0
        assert restored.hybrid_e_threshold == 15.0
        assert restored.hybrid_alpha == 0.25


# ============================================================
# Resolution Computation Tests
# ============================================================

class TestResolution:
    """Tests for resolution computation."""

    def test_perfect_prediction(self):
        from utils.common import compute_resolution_sigma
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([10.0, 20.0, 30.0])
        sigma = compute_resolution_sigma(y_true, y_pred)
        assert sigma == pytest.approx(0.0)

    def test_off_by_10_percent(self):
        from utils.common import compute_resolution_sigma
        y_true = np.array([10.0, 10.0])
        y_pred = np.array([11.0, 9.0])
        sigma = compute_resolution_sigma(y_true, y_pred)
        assert sigma == pytest.approx(0.1)


class TestPresel:
    """Tests for Spacal Pb preselection."""

    def test_presel_accepts_basic_modtype4_event(self):
        from data.presel import spacal_pb_presel_mask

        mask = spacal_pb_presel_mask(
            front_np=np.array([6.0]),
            back_np=np.array([0.5]),
            cell_x_np=np.array([0.0]),
            cell_y_np=np.array([0.0]),
            imodx_np=np.array([1]),
            jmody_np=np.array([1]),
            seed_entry_x=0.0,
            seed_entry_y=0.0,
            sig_flux_prod_vertex_z=0.0,
            modtype_fn=lambda imodx, jmody: np.full_like(imodx, 4),
        )
        assert mask is not None
        assert mask.tolist() == [True]

    def test_presel_rejects_large_vertex_z(self):
        from data.presel import spacal_pb_presel_mask

        mask = spacal_pb_presel_mask(
            front_np=np.array([6.0]),
            back_np=np.array([0.5]),
            cell_x_np=np.array([0.0]),
            cell_y_np=np.array([0.0]),
            imodx_np=np.array([1]),
            jmody_np=np.array([1]),
            seed_entry_x=0.0,
            seed_entry_y=0.0,
            sig_flux_prod_vertex_z=250.0,
            modtype_fn=lambda imodx, jmody: np.full_like(imodx, 4),
        )
        assert mask is None


class TestTrainingLoop:
    """Smoke tests for the single-process training loop."""

    def test_train_one_epoch_records_optimizer_step(self):
        from torch.utils.data import DataLoader
        from training.loop import train_one_epoch

        class TinyDataset(torch.utils.data.Dataset):
            def __len__(self):
                return 2

            def __getitem__(self, idx):
                return {
                    "cell_features": torch.ones(2, 8) * float(idx + 1),
                    "cls_features": torch.tensor([float(idx + 1), 0.0, 0.0]),
                    "target": float(idx + 1),
                    "meta": {},
                }

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 1)

            def forward(self, cell_features, cell_mask, cls_features):
                return self.linear(cls_features)

        loader = DataLoader(TinyDataset(), batch_size=2, collate_fn=ecal_collate_fn)
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        records = []
        global_step = [0]
        loss, should_stop = train_one_epoch(
            model,
            loader,
            torch.device("cpu"),
            optimizer,
            torch.nn.MSELoss(),
            optimizer_step_records=records,
            global_step_counter=global_step,
        )
        assert np.isfinite(loss)
        assert should_stop is False
        assert global_step == [1]
        assert records and records[0]["optimizer_step"] == 1


class TestPlotting:
    """Smoke tests for plotting functions."""

    def test_resolution_plot_writes_png(self, tmp_path):
        from plotting import plot_resolution_distribution

        out = plot_resolution_distribution(
            np.array([10.0, 20.0, 30.0]),
            np.array([10.5, 19.5, 31.0]),
            tmp_path / "resolution.png",
        )
        assert out.exists()
        assert out.stat().st_size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])