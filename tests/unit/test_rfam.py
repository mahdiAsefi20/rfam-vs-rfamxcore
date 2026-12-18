import pytest
import torch

from models.attention.rfam import _AttentionBlock
from registry import ATTENTIONS


def test_attention_block_output_shapes():
    model = _AttentionBlock(in_channels=64)
    U_1 = torch.randn(2, 64, 37, 37)  # noqa: N806
    U_2 = torch.randn(2, 64, 37, 37)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    assert A_1.shape == (2, 1, 37, 37)
    assert A_2.shape == (2, 1, 37, 37)


def test_attention_block_value_range():
    model = _AttentionBlock(in_channels=64)
    U_1 = torch.randn(4, 64, 16, 16)  # noqa: N806
    U_2 = torch.randn(4, 64, 16, 16)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    assert A_1.min() >= 0.0
    assert A_1.max() <= 1.0
    assert A_2.min() >= 0.0
    assert A_2.max() <= 1.0


def test_attention_block_gradient_flow():
    model = _AttentionBlock(in_channels=8)
    U_1 = torch.randn(2, 8, 8, 8, requires_grad=True)  # noqa: N806
    U_2 = torch.randn(2, 8, 8, 8, requires_grad=True)  # noqa: N806
    A_1, A_2 = model(U_1, U_2)  # noqa: N806
    loss = A_1.sum() + A_2.sum()
    loss.backward()
    assert U_1.grad is not None
    assert U_2.grad is not None
    assert U_1.grad.norm() > 0
    assert U_2.grad.norm() > 0


def test_attention_block_conv2_is_3x3():
    model = _AttentionBlock(in_channels=64)
    assert model.conv2.kernel_size == (3, 3)
    assert model.conv2.padding == (1, 1)


def test_attention_block_spatial_context():
    torch.manual_seed(0)
    model = _AttentionBlock(in_channels=8).eval()
    U_1 = torch.zeros(1, 8, 9, 9)  # noqa: N806
    U_2 = torch.zeros(1, 8, 9, 9)  # noqa: N806
    with torch.no_grad():
        A_1_before, _ = model(U_1, U_2)  # noqa: N806
        U_1[:, :, 4, 4] = 1.0
        A_1_after, _ = model(U_1, U_2)  # noqa: N806
    diff = (A_1_before - A_1_after).abs()[0, 0]
    assert diff[4, 4] > 0
    assert diff[3:6, 3:6].sum() > diff[4, 4]


def test_attention_registry_removed():
    with pytest.raises(KeyError):
        ATTENTIONS.get("rfam")
