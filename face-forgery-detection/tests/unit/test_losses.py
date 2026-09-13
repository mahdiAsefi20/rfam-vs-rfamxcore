import pytest
import torch

from losses.ce import WeightedCELoss
from losses.composite import LossComposite
from losses.consistency import ConsistencyCosLoss, ConsistencyL1Loss, ConsistencyL2Loss
from losses.similarity import SimilarityMSELoss
from registry import LOSSES


class TestWeightedCELoss:
    def test_default_weights(self):
        loss_fn = WeightedCELoss()
        logits = torch.tensor([[2.0, 1.0], [0.5, 1.5]])
        labels = torch.tensor([1, 0])
        loss = loss_fn(logits, labels)
        assert loss.ndim == 0
        assert loss > 0

    def test_custom_class_weights(self):
        loss_fn = WeightedCELoss(real_weight=5.0, fake_weight=1.0)
        logits = torch.tensor([[2.0, 1.0], [0.5, 1.5]])
        labels = torch.tensor([1, 0])
        loss = loss_fn(logits, labels)
        assert loss.ndim == 0

    def test_matches_manual_calculation(self):
        ce = torch.nn.CrossEntropyLoss(weight=torch.tensor([4.0, 1.0], dtype=torch.float))
        loss_fn = WeightedCELoss(real_weight=4.0, fake_weight=1.0)
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = torch.tensor([0, 1])
        expected = ce(logits, labels)
        actual = loss_fn(logits, labels)
        assert torch.allclose(actual, expected)

    def test_real_weight_applies_to_real_class(self):
        """real_weight=4.0 must upweight class 0 (real), not class 1 (fake)."""
        loss_fn = WeightedCELoss(real_weight=4.0, fake_weight=1.0)
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = torch.tensor([0, 1])

        loss_real_heavy = loss_fn(logits, labels)

        ce_real_class0 = torch.nn.CrossEntropyLoss(
            weight=torch.tensor([4.0, 1.0], dtype=torch.float)
        )
        expected = ce_real_class0(logits, labels)
        assert torch.allclose(loss_real_heavy, expected)

    def test_gradient_flow(self):
        loss_fn = WeightedCELoss()
        logits = torch.tensor([[2.0, 1.0], [0.5, 1.5]], requires_grad=True)
        labels = torch.tensor([1, 0])
        loss = loss_fn(logits, labels)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.shape == logits.shape

    def test_registered(self):
        assert LOSSES.get("ce") is WeightedCELoss


class TestSimilarityMSELoss:
    def test_output_shape(self):
        loss_fn = SimilarityMSELoss()
        pred = torch.randn(2, 1, 5, 5)
        gt = torch.randn(2, 1, 5, 5)
        loss = loss_fn(pred, gt)
        assert loss.ndim == 0

    def test_identical_maps_zero_loss(self):
        loss_fn = SimilarityMSELoss()
        x = torch.randn(2, 1, 5, 5)
        loss = loss_fn(x, x)
        assert torch.allclose(loss, torch.tensor(0.0))

    def test_known_mse_value(self):
        loss_fn = SimilarityMSELoss()
        pred = torch.ones(2, 1, 5, 5)
        gt = torch.zeros(2, 1, 5, 5)
        loss = loss_fn(pred, gt)
        expected = torch.tensor(1.0)
        assert torch.allclose(loss, expected)

    def test_gradient_flow(self):
        loss_fn = SimilarityMSELoss()
        pred = torch.randn(2, 1, 5, 5, requires_grad=True)
        gt = torch.randn(2, 1, 5, 5)
        loss = loss_fn(pred, gt)
        loss.backward()
        assert pred.grad is not None
        assert pred.grad.shape == pred.shape

    def test_registered(self):
        assert LOSSES.get("similarity_mse") is SimilarityMSELoss


class TestConsistencyCosLoss:
    def test_identical_features_zero_loss(self):
        loss_fn = ConsistencyCosLoss()
        feat = torch.randn(4, 64)
        loss = loss_fn(feat, feat)
        assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)

    def test_opposite_features_max_loss(self):
        """CORE Eq. 1-2 penalizes the SQUARED deviation: (1 - (-1))**2 = 4."""
        loss_fn = ConsistencyCosLoss()
        feat_v1 = torch.ones(4, 64)
        feat_v2 = -torch.ones(4, 64)
        loss = loss_fn(feat_v1, feat_v2)
        expected = (1.0 - (-1.0)) ** 2
        assert torch.allclose(loss, torch.tensor(expected).float())

    def test_orthogonal_features_loss_one(self):
        """cos = 0 per row -> (1 - 0)**2 = 1."""
        loss_fn = ConsistencyCosLoss()
        q, _ = torch.linalg.qr(torch.randn(8, 64))
        feat_v1 = q[:4]
        feat_v2 = q[4:]
        loss = loss_fn(feat_v1, feat_v2)
        assert torch.allclose(loss, torch.tensor(1.0), atol=1e-5)

    def test_matches_manual_squared_deviation(self):
        """Loss equals mean((1 - cos)**2) computed by hand on random pairs."""
        loss_fn = ConsistencyCosLoss()
        torch.manual_seed(0)
        feat_v1 = torch.randn(5, 32)
        feat_v2 = torch.randn(5, 32)
        v1_n = feat_v1 / feat_v1.norm(dim=1, keepdim=True)
        v2_n = feat_v2 / feat_v2.norm(dim=1, keepdim=True)
        cos_sim = (v1_n * v2_n).sum(dim=1)
        expected = ((1.0 - cos_sim) ** 2).mean()
        assert torch.allclose(loss_fn(feat_v1, feat_v2), expected)

    def test_equivalent_to_mse_with_ones(self):
        """Numerically equivalent to the official MSELoss(cos, ones)."""
        loss_fn = ConsistencyCosLoss()
        torch.manual_seed(1)
        feat_v1 = torch.randn(6, 16)
        feat_v2 = torch.randn(6, 16)
        v1_n = torch.nn.functional.normalize(feat_v1, dim=1)
        v2_n = torch.nn.functional.normalize(feat_v2, dim=1)
        cos_sim = (v1_n * v2_n).sum(dim=1)
        expected = torch.nn.functional.mse_loss(cos_sim, torch.ones_like(cos_sim))
        assert torch.allclose(loss_fn(feat_v1, feat_v2), expected)

    def test_batch_half_pairing_row_wise(self):
        """Stacked batch [v1s; v2s] pairs row i with row i, same as explicit pairs.

        Mirrors rfam_core's forward: the batch is split in half, view 1 rows
        pair with view 2 rows, and per-pair losses must equal the batched loss.
        """
        loss_fn = ConsistencyCosLoss()
        torch.manual_seed(2)
        feat_v1 = torch.randn(4, 32)
        feat_v2 = torch.randn(4, 32)
        batched = loss_fn(feat_v1, feat_v2)

        pair_losses = torch.stack(
            [loss_fn(feat_v1[i : i + 1], feat_v2[i : i + 1]) for i in range(4)]
        )
        assert torch.allclose(batched, pair_losses.mean())

    def test_output_is_non_negative(self):
        loss_fn = ConsistencyCosLoss()
        feat_v1 = torch.randn(4, 64)
        feat_v2 = torch.randn(4, 64)
        loss = loss_fn(feat_v1, feat_v2)
        assert loss >= 0

    def test_gradient_flow(self):
        loss_fn = ConsistencyCosLoss()
        feat_v1 = torch.randn(4, 64, requires_grad=True)
        feat_v2 = torch.randn(4, 64, requires_grad=True)
        loss = loss_fn(feat_v1, feat_v2)
        loss.backward()
        assert feat_v1.grad is not None
        assert feat_v2.grad is not None

    def test_registered(self):
        assert LOSSES.get("consistency_cos") is ConsistencyCosLoss


class TestConsistencyL1Loss:
    def test_identical_features_zero_loss(self):
        loss_fn = ConsistencyL1Loss()
        feat = torch.randn(4, 64)
        loss = loss_fn(feat, feat)
        assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)

    def test_l1_value(self):
        loss_fn = ConsistencyL1Loss()
        v1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        v2 = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        expected = torch.nn.functional.l1_loss(v1, v2)
        loss = loss_fn(v1, v2)
        assert torch.allclose(loss, expected)

    def test_gradient_flow(self):
        loss_fn = ConsistencyL1Loss()
        feat_v1 = torch.randn(4, 64, requires_grad=True)
        feat_v2 = torch.randn(4, 64, requires_grad=True)
        loss = loss_fn(feat_v1, feat_v2)
        loss.backward()
        assert feat_v1.grad is not None

    def test_registered(self):
        assert LOSSES.get("consistency_l1") is ConsistencyL1Loss


class TestConsistencyL2Loss:
    def test_identical_features_zero_loss(self):
        loss_fn = ConsistencyL2Loss()
        feat = torch.randn(4, 64)
        loss = loss_fn(feat, feat)
        assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)

    def test_l2_value(self):
        loss_fn = ConsistencyL2Loss()
        v1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        v2 = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        expected = torch.nn.functional.mse_loss(v1, v2)
        loss = loss_fn(v1, v2)
        assert torch.allclose(loss, expected)

    def test_gradient_flow(self):
        loss_fn = ConsistencyL2Loss()
        feat_v1 = torch.randn(4, 64, requires_grad=True)
        feat_v2 = torch.randn(4, 64, requires_grad=True)
        loss = loss_fn(feat_v1, feat_v2)
        loss.backward()
        assert feat_v1.grad is not None

    def test_registered(self):
        assert LOSSES.get("consistency_l2") is ConsistencyL2Loss


class TestLossComposite:
    def test_single_loss(self):
        composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
        ])
        model_output = {"logits": torch.randn(4, 2)}
        labels = torch.randint(0, 2, (4,))
        total, details = composite(model_output, labels)
        assert total.ndim == 0
        assert total > 0
        assert "ce" in details

    def test_weighted_sum(self):
        composite = LossComposite([
            {"name": "ce", "weight": 2.0, "real_weight": 4.0},
            {"name": "similarity_mse", "weight": 3.0},
        ])
        pred_sim = torch.randn(4, 25, 25)
        gt_sim = torch.randn(4, 25, 25)
        model_output = {"logits": torch.randn(4, 2), "pred_sim": pred_sim, "gt_sim": gt_sim}
        labels = torch.randint(0, 2, (4,))
        total, details = composite(model_output, labels)
        expected = 2.0 * details["ce"] + 3.0 * details["similarity_mse"]
        assert torch.allclose(total, expected)

    def test_consistency_loss_selection(self):
        composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": 0.1},
        ])
        model_output = {
            "logits": torch.randn(4, 2),
            "feat_v1": torch.randn(4, 64),
            "feat_v2": torch.randn(4, 64),
        }
        labels = torch.randint(0, 2, (4,))
        with pytest.warns(UserWarning, match="falling back to full vector"):
            total, details = composite(model_output, labels)
        assert total.ndim == 0
        assert "ce" in details
        assert "consistency_cos" in details

    def test_gradient_flow(self):
        composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "similarity_mse", "weight": 10.0},
        ])
        logits = torch.randn(4, 2, requires_grad=True)
        pred_sim = torch.randn(4, 25, 25, requires_grad=True)
        gt_sim = torch.randn(4, 25, 25)
        model_output = {"logits": logits, "pred_sim": pred_sim, "gt_sim": gt_sim}
        labels = torch.randint(0, 2, (4,))
        total, _ = composite(model_output, labels)
        total.backward()
        assert logits.grad is not None
        assert pred_sim.grad is not None

    def test_auto_selects_applicable_losses(self):
        composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "similarity_mse", "weight": 10.0},
            {"name": "consistency_cos", "weight": 0.1},
        ])
        model_output = {
            "logits": torch.randn(4, 2),
            "pred_sim": torch.randn(4, 25, 25),
            "gt_sim": torch.randn(4, 25, 25),
        }
        labels = torch.randint(0, 2, (4,))
        total, details = composite(model_output, labels)
        assert "ce" in details
        assert "similarity_mse" in details
        assert "consistency_cos" not in details

    def test_rfam_core_config_loss_weights_balanced(self):
        """Consistency loss must not dominate classification by >10x."""
        import yaml
        with open("configs/rfam_core.yaml") as f:
            cfg = yaml.safe_load(f)
        loss_cfg = {entry["name"]: entry["weight"] for entry in cfg["loss"]}
        ce_weight = loss_cfg.get("ce", 1.0)
        consistency_weight = loss_cfg.get("consistency_cos", 1.0)
        ratio = consistency_weight / ce_weight
        assert ratio == 2.0, (
            f"Consistency/CE weight ratio should be 2.0 per CORE paper (alpha=2), got {ratio:.1f}"
        )
