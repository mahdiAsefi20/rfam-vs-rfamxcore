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
