import torch

from models.backbones.xception import XceptionBackbone
from models.fusion.concat import ConcatFusion


class TestDetectorRFAMxCOREMode:
    def test_forward_output_keys_and_shapes(self):
        from models.detector import Detector
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        batch = 4
        rgb = torch.randn(batch, 3, 299, 299)
        freq = torch.randn(batch, 3, 299, 299)
        out = model(rgb, freq)
        assert isinstance(out, dict)
        assert "logits" in out
        assert "feat_v1" in out
        assert "feat_v2" in out
        assert out["logits"].shape == (batch, 2)
        assert out["feat_v1"].shape == (batch // 2, 7008)
        assert out["feat_v2"].shape == (batch // 2, 7008)

    def test_forward_gradient_flow(self):
        from models.detector import Detector
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        batch = 4
        rgb = torch.randn(batch, 3, 299, 299, requires_grad=True)
        freq = torch.randn(batch, 3, 299, 299, requires_grad=True)
        out = model(rgb, freq)
        loss = out["logits"].sum()
        loss.backward()
        assert rgb.grad is not None
        assert freq.grad is not None
        assert rgb.grad.norm() > 0
        assert freq.grad.norm() > 0

    def test_attention_blocks_are_separate_modules(self):
        from models.detector import Detector
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        assert hasattr(model, "rfam_low")
        assert hasattr(model, "rfam_mid")
        assert hasattr(model, "rfam_high")
        assert model.rfam_low.conv1.in_channels == 2 * 728
        assert model.rfam_mid.conv1.in_channels == 2 * 728
        assert model.rfam_high.conv1.in_channels == 2 * 2048

    def test_output_values_reasonable(self):
        from models.detector import Detector
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        model.eval()
        batch = 4
        rgb = torch.randn(batch, 3, 299, 299)
        freq = torch.randn(batch, 3, 299, 299)
        with torch.no_grad():
            out = model(rgb, freq)
        assert not torch.isnan(out["logits"]).any()
        assert not torch.isinf(out["logits"]).any()

    def test_fusion_does_not_share_between_views(self):
        from models.detector import Detector
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        model.eval()
        batch = 4
        rgb = torch.randn(batch, 3, 299, 299)
        freq = torch.randn(batch, 3, 299, 299)
        with torch.no_grad():
            out1 = model(rgb, freq)
            out2 = model(rgb + 0.1, freq)
        assert not torch.allclose(out1["logits"], out2["logits"])
