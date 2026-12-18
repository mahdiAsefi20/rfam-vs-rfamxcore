import torch

from models.backbones.xception import XceptionBackbone
from registry import BACKBONES


def _count_near_zero_weights(model, tol=1e-8):
    total = 0
    near_zero = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            total += m.weight.data.numel()
            near_zero += (m.weight.data.abs() < tol).sum().item()
    return total, near_zero


def test_xception_init_weights_applied():
    model = XceptionBackbone(fc_in_features=2048, num_classes=2, pretrained=False)
    total, near_zero = _count_near_zero_weights(model)
    assert total > 0
    ratio = near_zero / total
    assert ratio < 0.01, f"Too many near-zero weights ({ratio:.2%}), init may have failed"


def test_pretrained_weights_not_overwritten_by_init():
    """_init_weights must run BEFORE _load_pretrained, not after."""
    import types

    call_order = []
    original_init = XceptionBackbone._init_weights
    original_load = XceptionBackbone._load_pretrained

    def tracked_init(self):
        call_order.append("init_weights")
        original_init(self)

    def tracked_load(self, fc_in_features, num_classes):
        call_order.append("load_pretrained")

    XceptionBackbone._init_weights = tracked_init
    XceptionBackbone._load_pretrained = tracked_load
    try:
        _ = XceptionBackbone(fc_in_features=2048, num_classes=2, pretrained=True)
    finally:
        XceptionBackbone._init_weights = original_init
        XceptionBackbone._load_pretrained = original_load

    assert call_order[0] == "init_weights", (
        f"_init_weights must run first, got: {call_order}"
    )
    assert call_order[1] == "load_pretrained", (
        f"_load_pretrained must run second, got: {call_order}"
    )


def test_xception_registry():
    cls = BACKBONES.get("xception")
    assert cls is XceptionBackbone


def test_xception_forward_shape_baseline():
    model = XceptionBackbone(fc_in_features=2048, num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 299, 299)
    out = model(x)
    assert out.shape == (2, 2)


def test_xception_block_1_shape():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 299, 299)
    f1 = model.block_1(x)
    assert f1.shape[1] == 728
    assert f1.shape[0] == 2


def test_xception_block_2_shape():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    f1 = torch.randn(2, 728, 19, 19)
    f2 = model.block_2(f1)
    assert f2.shape[1] == 728
    assert f2.shape[0] == 2


def test_xception_block_3_shape():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    f2 = torch.randn(2, 728, 19, 19)
    f3 = model.block_3(f2)
    assert f3.shape[1] == 2048
    assert f3.shape[0] == 2


def test_xception_block_4_classification():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    feat = torch.randn(2, 625)
    out = model.block_4(feat)
    assert out.shape == (2, 2)


def test_xception_block_4_tuple_mode():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False, return_tuple=True)
    feat = torch.randn(2, 625)
    result = model.block_4(feat)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0].shape == (2, 625)
    assert result[1].shape == (2, 2)


def test_xception_block_4_non_tuple_default():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    feat = torch.randn(2, 625)
    result = model.block_4(feat)
    assert not isinstance(result, tuple)


def test_xception_fc_in_features_configurable():
    model = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
    assert model.fc.in_features == 3504
    assert model.fc.out_features == 2
    feat = torch.randn(2, 3504)
    out = model.block_4(feat)
    assert out.shape == (2, 2)


def test_xception_num_classes_configurable():
    model = XceptionBackbone(fc_in_features=2048, num_classes=5, pretrained=False)
    assert model.fc.out_features == 5
    x = torch.randn(2, 3, 299, 299)
    out = model(x)
    assert out.shape == (2, 5)


def test_xception_end_to_end_block_chain():
    model = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 299, 299)
    f1 = model.block_1(x)
    f2 = model.block_2(f1)
    f3 = model.block_3(f2)
    feat = torch.randn(2, 625)
    out = model.block_4(feat)
    assert f1.shape == (2, 728, 19, 19)
    assert f2.shape == (2, 728, 19, 19)
    assert f3.shape == (2, 2048, 10, 10)
    assert out.shape == (2, 2)
