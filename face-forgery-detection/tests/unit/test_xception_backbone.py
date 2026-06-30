import torch

from models.backbones.xception import XceptionBackbone
from registry import BACKBONES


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
