import importlib.util

import pytest

from models.backbones.timm_backbone import TimmBackbone
from registry import BACKBONES

torch = pytest.importorskip("torch")

TIMM_AVAILABLE = importlib.util.find_spec("timm") is not None


@pytest.mark.skipif(not TIMM_AVAILABLE, reason="timm not installed")
def test_timm_registry():
    cls = BACKBONES.get("timm")
    assert cls is TimmBackbone


@pytest.mark.skipif(not TIMM_AVAILABLE, reason="timm not installed")
def test_timm_forward_shape():
    model = TimmBackbone(model_name="resnet18", fc_in_features=512, num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 2)


@pytest.mark.skipif(not TIMM_AVAILABLE, reason="timm not installed")
def test_timm_block_4_shape():
    model = TimmBackbone(model_name="resnet18", fc_in_features=512, num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    f1 = model.block_1(x)
    f2 = model.block_2(x)
    f3 = model.block_3(x)
    out = model.block_4(x)
    assert f1 is not None
    assert f2 is not None
    assert f3 is not None
    assert out.shape == (2, 2)
