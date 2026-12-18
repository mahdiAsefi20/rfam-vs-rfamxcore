import torch

from losses.focal import FocalLoss
from registry import LOSSES


class TestFocalLoss:
    def test_output_is_scalar(self):
        loss_fn = FocalLoss()
        logits = torch.tensor([[2.0, 1.0], [0.5, 1.5]])
        labels = torch.tensor([0, 1])
        loss = loss_fn(logits, labels)
        assert loss.ndim == 0

    def test_output_is_non_negative(self):
        loss_fn = FocalLoss()
        logits = torch.randn(8, 2)
        labels = torch.randint(0, 2, (8,))
        loss = loss_fn(logits, labels)
        assert loss >= 0

    def test_gamma_zero_reduces_to_weighted_ce(self):
        loss_fn_focal = FocalLoss(gamma=0.0, real_weight=1.0, fake_weight=1.0)
        loss_fn_ce = torch.nn.CrossEntropyLoss()
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]])
        labels = torch.tensor([0, 1, 1])
        focal_loss = loss_fn_focal(logits, labels)
        ce_loss = loss_fn_ce(logits, labels)
        assert torch.allclose(focal_loss, ce_loss, atol=1e-5)

    def test_high_gamma_down_weights_easy_examples(self):
        loss_fn = FocalLoss(gamma=5.0)
        easy_logits = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
        labels = torch.tensor([0, 1])
        easy_loss = loss_fn(easy_logits, labels)

        hard_logits = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        hard_loss = loss_fn(hard_logits, labels)

        assert easy_loss < hard_loss

    def test_class_weights_applied(self):
        loss_fn_real_heavy = FocalLoss(gamma=0.0, real_weight=4.0, fake_weight=1.0)
        loss_fn_fake_heavy = FocalLoss(gamma=0.0, real_weight=1.0, fake_weight=4.0)
        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = torch.tensor([0, 1])
        loss_real = loss_fn_real_heavy(logits, labels)
        loss_fake = loss_fn_fake_heavy(logits, labels)
        assert loss_real != loss_fake

    def test_gradient_flow(self):
        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(4, 2, requires_grad=True)
        labels = torch.randint(0, 2, (4,))
        loss = loss_fn(logits, labels)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.shape == logits.shape

    def test_registered(self):
        assert LOSSES.get("focal") is FocalLoss

    def test_unweighted_ce_hand_computed(self):
        """Focal factor derives from UNWEIGHTED CE; class weights apply outside.

        Fixture: logits=[[1,2],[3,4]], labels=[0,1], gamma=2.0.
        Hand-computed (stdlib math, no torch): ce=[1.3132616875182228,
        0.31326168751822286], pt=[0.2689414213699951, 0.7310585786300049].
        """
        import math

        logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = torch.tensor([0, 1])
        gamma = 2.0
        ce0 = 1.3132616875182228
        ce1 = 0.31326168751822286
        f0 = (1.0 - math.exp(-ce0)) ** gamma
        f1 = (1.0 - math.exp(-ce1)) ** gamma

        expected_neutral = (f0 * ce0 + f1 * ce1) / 2.0
        expected_real4 = (4.0 * f0 * ce0 + f1 * ce1) / 2.0

        loss_neutral = FocalLoss(gamma=gamma, real_weight=1.0, fake_weight=1.0)(logits, labels)
        loss_real4 = FocalLoss(gamma=gamma, real_weight=4.0, fake_weight=1.0)(logits, labels)
        assert torch.allclose(
            loss_neutral, torch.tensor(expected_neutral, dtype=loss_neutral.dtype)
        )
        assert torch.allclose(loss_real4, torch.tensor(expected_real4, dtype=loss_real4.dtype))

        # Old double-weighted bug: pt=exp(-4*ce) on the real sample gives
        # mean ~= 2.610442687327378, which the corrected value must differ from.
        old_buggy = 2.610442687327378
        assert abs(loss_real4.item() - old_buggy) > 1e-3
        assert abs(loss_real4.item() - 1.4150656355770035) < 1e-6
