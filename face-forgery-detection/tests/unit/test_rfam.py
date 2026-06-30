import torch

from models.attention.rfam import RFAM
from registry import ATTENTIONS


def test_rfam_output_shapes():
    model = RFAM(in_channels=64, num_scales=1)
    U_1 = torch.randn(2, 64, 37, 37)  # noqa: N806
    U_2 = torch.randn(2, 64, 37, 37)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    assert A_1.shape == (2, 1, 37, 37)
    assert A_2.shape == (2, 1, 37, 37)


def test_rfam_value_range():
    model = RFAM(in_channels=64, num_scales=1)
    U_1 = torch.randn(4, 64, 16, 16)  # noqa: N806
    U_2 = torch.randn(4, 64, 16, 16)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    assert A_1.min() >= 0.0
    assert A_1.max() <= 1.0
    assert A_2.min() >= 0.0
    assert A_2.max() <= 1.0


def test_rfam_gradient_flow():
    model = RFAM(in_channels=8, num_scales=1)
    U_1 = torch.randn(2, 8, 8, 8, requires_grad=True)  # noqa: N806
    U_2 = torch.randn(2, 8, 8, 8, requires_grad=True)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    loss = A_1.sum() + A_2.sum()
    loss.backward()
    assert U_1.grad is not None
    assert U_2.grad is not None
    assert U_1.grad.norm() > 0
    assert U_2.grad.norm() > 0


def test_rfam_multiple_scales():
    model = RFAM(in_channels=64, num_scales=3)
    assert len(model.scales) == 3
    U_1 = torch.randn(2, 64, 16, 16)  # noqa: N806
    U_2 = torch.randn(2, 64, 16, 16)  # noqa: N806
    A_1_0, A_2_0 = model.scales[0](U_1, U_2)  # noqa: N806
    A_1_1, A_2_1 = model.scales[1](U_1, U_2)  # noqa: N806
    A_1_2, A_2_2 = model.scales[2](U_1, U_2)  # noqa: N806
    assert A_1_0.shape == (2, 1, 16, 16)
    assert A_1_1.shape == (2, 1, 16, 16)
    assert A_1_2.shape == (2, 1, 16, 16)
    different = (
        (A_1_0 - A_1_1).abs().max() > 1e-6
        or (A_2_0 - A_2_1).abs().max() > 1e-6
        or (A_1_0 - A_1_2).abs().max() > 1e-6
    )
    assert different, "Multiple scales should have different weights"


def test_rfam_registry():
    cls = ATTENTIONS.get("rfam")
    assert cls is RFAM
