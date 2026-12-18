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

class TestDetectorAttentionGating:
    def _make_model(self):
        from models.detector import Detector

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        model.eval()
        return model

    def test_mid_features_are_block2_of_attended_low(self):
        torch.manual_seed(42)
        model = self._make_model()
        rgb = torch.randn(2, 3, 299, 299)
        freq = torch.randn(2, 3, 299, 299)
        with torch.no_grad():
            streams = model._process_dual_stream(rgb, freq)
        u1_low, a1_low = streams[0]
        u2_low, a2_low = streams[1]
        u1_mid, _ = streams[2]
        u2_mid, _ = streams[3]
        assert torch.allclose(u1_mid, model.backbone.block_2(u1_low * a1_low), atol=1e-6)
        assert torch.allclose(u2_mid, model.backbone.block_2(u2_low * a2_low), atol=1e-6)

    def test_high_features_are_block3_of_attended_mid(self):
        torch.manual_seed(42)
        model = self._make_model()
        rgb = torch.randn(2, 3, 299, 299)
        freq = torch.randn(2, 3, 299, 299)
        with torch.no_grad():
            streams = model._process_dual_stream(rgb, freq)
        u1_mid, a1_mid = streams[2]
        u2_mid, a2_mid = streams[3]
        u1_high, _ = streams[4]
        u2_high, _ = streams[5]
        assert torch.allclose(u1_high, model.backbone.block_3(u1_mid * a1_mid), atol=1e-6)
        assert torch.allclose(u2_high, model.backbone.block_3(u2_mid * a2_mid), atol=1e-6)

    def test_low_features_fed_to_fusion_are_raw_block1_outputs(self):
        torch.manual_seed(42)
        model = self._make_model()
        rgb = torch.randn(2, 3, 299, 299)
        freq = torch.randn(2, 3, 299, 299)
        with torch.no_grad():
            streams = model._process_dual_stream(rgb, freq)
        u1_low, _ = streams[0]
        u2_low, _ = streams[1]
        assert torch.allclose(u1_low, model.backbone.block_1(rgb), atol=1e-6)
        assert torch.allclose(u2_low, model.backbone.block_1(freq), atol=1e-6)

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
