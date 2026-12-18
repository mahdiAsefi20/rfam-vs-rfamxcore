import torch

from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.mpsm import MPSM


class TestDetectorMPSMHead:
    def _make_model(self, k=5, batch=4):
        backbone = XceptionBackbone(fc_in_features=k * k * k * k, num_classes=2, pretrained=False)
        fusion = MPSM(k=k)
        return Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

    def test_head_in_is_k2_squared(self):
        model = self._make_model(k=5)
        assert model.head.in_features == 625
        assert model.head.out_features == 2

    def test_custom_k(self):
        model = self._make_model(k=3)
        assert model.head.in_features == 81

    def test_forward_runs_full_map(self):
        model = self._make_model(k=5)
        batch = 4
        rgb = torch.randn(batch, 3, 299, 299)
        freq = torch.randn(batch, 3, 299, 299)
        out = model(rgb, freq)
        assert out["logits"].shape == (batch, 2)
        assert out["pred_sim"].shape == (batch, 25, 25)

    def test_forward_gradient_reaches_mpsm_map(self):
        model = self._make_model(k=5)
        rgb = torch.randn(2, 3, 299, 299, requires_grad=True)
        freq = torch.randn(2, 3, 299, 299, requires_grad=True)
        out = model(rgb, freq)
        grads = {}
        out["pred_sim"].retain_grad()
        out["pred_sim"].register_hook(
            lambda g: grads.setdefault("sim", g.clone()))
        out["logits"].sum().backward()
        assert "sim" in grads
        assert grads["sim"].abs().sum() > 0
        assert rgb.grad is not None
        assert freq.grad is not None
