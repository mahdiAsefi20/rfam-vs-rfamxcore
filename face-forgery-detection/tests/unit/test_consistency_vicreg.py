"""VICReg consistency: frozen projection, three terms, and composite routing.

Phase C, item C1. The point of the loss is that cosine alone is already ~1, so
the invariance gradient is small; the variance and covariance terms are what
can still act on a collapsed projection. These tests pin the pieces that make
that claim checkable: a frozen seeded projection, a collapse-sensitive variance
term, and per-term values exposed for logging.
"""

import pytest
import torch

from losses.composite import LossComposite
from losses.consistency import ConsistencyVICRegLoss
from registry import LOSSES


def _views(batch=6, dim=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    v1 = torch.randn(batch, dim, generator=generator)
    v2 = v1 + 0.1 * torch.randn(batch, dim, generator=generator)
    return v1, v2


class TestProjection:
    def test_registered(self):
        assert LOSSES.get("consistency_vicreg") is ConsistencyVICRegLoss

    def test_has_no_learnable_parameters(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        loss_fn(*_views())
        assert list(loss_fn.parameters()) == []

    def test_projection_is_frozen_and_cached(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v1, v2 = _views()
        loss_fn(v1, v2)
        first = loss_fn._projections[32].clone()
        loss_fn(v1, v2)
        assert torch.equal(first, loss_fn._projections[32])
        assert not loss_fn._projections[32].requires_grad

    def test_same_seed_is_reproducible_different_seed_differs(self):
        a = ConsistencyVICRegLoss(proj_dim=16, seed=0)
        b = ConsistencyVICRegLoss(proj_dim=16, seed=0)
        c = ConsistencyVICRegLoss(proj_dim=16, seed=1)
        v1, v2 = _views()
        a(v1, v2)
        b(v1, v2)
        c(v1, v2)
        assert torch.equal(a._projections[32], b._projections[32])
        assert not torch.equal(a._projections[32], c._projections[32])

    def test_distinct_projections_per_input_dimension(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        loss_fn(*_views(dim=32))
        loss_fn(*_views(dim=64))
        assert set(loss_fn._projections) == {32, 64}
        assert loss_fn._projections[32].shape == (32, 16)
        assert loss_fn._projections[64].shape == (64, 16)

    def test_projection_shape_follows_proj_dim(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=7)
        loss_fn(*_views())
        assert loss_fn._projections[32].shape == (32, 7)


class TestTerms:
    def test_identical_views_have_zero_invariance(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v, _ = _views()
        loss_fn(v, v)
        assert loss_fn.last_terms["inv"].item() == pytest.approx(0.0, abs=1e-6)

    def test_different_views_have_positive_invariance(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v1, v2 = _views()
        loss_fn(v1, v2)
        assert loss_fn.last_terms["inv"].item() > 0.0

    def test_collapsed_batch_saturates_the_variance_hinge(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        constant = torch.ones(6, 32)
        loss_fn(constant, constant)
        assert loss_fn.last_terms["var"].item() == pytest.approx(1.0, abs=1e-5)

    def test_terms_are_non_negative(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=32)
        v1, v2 = _views(batch=10)
        loss_fn(v1, v2)
        for value in loss_fn.last_terms.values():
            assert value.item() >= 0.0

    def test_independent_noise_scores_at_the_covariance_floor(self):
        """20 samples, 64 dims: excess correlation must be ~0, not ~d/(n-1)."""
        generator = torch.Generator().manual_seed(3)
        v1 = torch.randn(10, 64, generator=generator)
        v2 = torch.randn(10, 64, generator=generator)
        loss_fn = ConsistencyVICRegLoss(proj_dim=64)
        loss_fn(v1, v2)
        assert loss_fn.last_terms["cov"].item() < 0.05
        # The raw mean squared correlation sits near the 1/(n-1) floor.
        assert loss_fn.last_terms["cov_raw"].item() < 0.15

    def test_collapsed_feature_dims_saturate_the_covariance_term(self):
        """One shared direction across all dims: every correlation is 1."""
        generator = torch.Generator().manual_seed(4)
        shared = torch.randn(20, 1, generator=generator).expand(20, 64)
        loss_fn = ConsistencyVICRegLoss(proj_dim=64)
        loss_fn(shared[:10], shared[10:])
        assert loss_fn.last_terms["cov"].item() > 0.9

    def test_total_is_the_weighted_sum_of_the_terms(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16, var_weight=2.0, cov_weight=0.1)
        v1, v2 = _views()
        total = loss_fn(v1, v2)
        expected = (loss_fn.last_terms["inv"]
                    + 2.0 * loss_fn.last_terms["var"]
                    + 0.1 * loss_fn.last_terms["cov"])
        assert total.item() == pytest.approx(expected.item(), rel=1e-6)

    def test_is_symmetric_in_the_two_views(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v1, v2 = _views()
        forward = loss_fn(v1, v2).item()
        backward = loss_fn(v2, v1).item()
        assert forward == pytest.approx(backward, rel=1e-6)

    def test_gradient_reaches_both_views(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v1, v2 = _views()
        v1 = v1.requires_grad_(True)
        v2 = v2.requires_grad_(True)
        loss_fn(v1, v2).backward()
        assert v1.grad is not None and v1.grad.abs().sum() > 0
        assert v2.grad is not None and v2.grad.abs().sum() > 0

    def test_fp16_input_returns_finite_fp32_loss(self):
        loss_fn = ConsistencyVICRegLoss(proj_dim=16)
        v1, v2 = _views()
        loss = loss_fn(v1.half(), v2.half())
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)


class TestCompositeRouting:
    def _model_output(self, batch=4, seed=0):
        return {
            "feat_mid_v1": _views(batch, 16, seed)[0],
            "feat_mid_v2": _views(batch, 16, seed)[1],
            "feat_high_v1": _views(batch, 24, seed + 1)[0],
            "feat_high_v2": _views(batch, 24, seed + 1)[1],
        }

    def test_staged_levels_use_both_levels_and_expose_terms(self):
        composite = LossComposite([{
            "name": "consistency_vicreg", "weight": 2.0, "levels": "staged",
            "mid_weight": 0.3, "high_weight": 0.7, "proj_dim": 8,
        }])
        total, terms = composite(self._model_output(), labels=None)
        assert total.ndim == 0
        assert "consistency_vicreg" in terms
        for name in ("consistency_vicreg_inv", "consistency_vicreg_var",
                     "consistency_vicreg_cov"):
            assert name in terms
            assert terms[name].ndim == 0

    def test_validation_skips_consistency(self):
        composite = LossComposite([{
            "name": "consistency_vicreg", "weight": 2.0, "levels": "staged",
            "proj_dim": 8,
        }])
        total, terms = composite(self._model_output(), labels=None, training=False)
        assert total == 0.0
        assert terms == {}
