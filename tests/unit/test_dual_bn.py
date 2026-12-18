import torch

from models.backbones.dual_bn import DualBatchNorm2d
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion
from trainer.rfam_core_trainer import _early_bn_modules


def test_separate_stream_bn_creates_two_banks():
    model = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False,
                             separate_stream_bn=True)
    assert isinstance(model.bn1, DualBatchNorm2d)
    assert model.bn1.rgb is not model.bn1.freq
    state = model.state_dict()
    assert "bn1.rgb.weight" in state
    assert "bn1.freq.weight" in state


def test_streams_accumulate_independent_running_stats():
    model = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False,
                             separate_stream_bn=True)
    model.train()
    rgb = torch.rand(2, 3, 64, 64) * 0.1
    freq = torch.rand(2, 3, 64, 64) * 10.0

    model.set_stream("rgb")
    model.block_1(rgb)
    model.set_stream("freq")
    model.block_1(freq)

    assert model.bn1.rgb.running_mean is not model.bn1.freq.running_mean
    assert not torch.allclose(model.bn1.rgb.running_mean, model.bn1.freq.running_mean)


def test_shared_bn_remains_legacy_by_default():
    model = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
    assert isinstance(model.bn1, torch.nn.BatchNorm2d)
    assert "bn1.weight" in model.state_dict()


def test_early_bn_freeze_collects_dual_banks():
    backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False,
                                separate_stream_bn=True)
    model = Detector(backbone, ConcatFusion(), mode="rfam_core")
    bns = _early_bn_modules(model, 1)
    assert bns
    assert any(isinstance(bn, DualBatchNorm2d) for bn in bns)
    assert backbone.bn1 in bns
