import numpy as np
import torch

from visualization.heatmaps import generate_attention_heatmap


class MockRFAMModule:
    def __call__(self, u1, u2):
        attn = torch.sigmoid(torch.randn(u1.shape[0], 1, u1.shape[2], u1.shape[3]))
        return attn, attn.clone()


class MockRFAMConstModule:
    def __call__(self, u1, u2):
        attn = torch.full((u1.shape[0], 1, u1.shape[2], u1.shape[3]), 0.5)
        return attn, attn.clone()


class MockBackbone:
    def block_1(self, x):
        return torch.randn(x.shape[0], 728, 14, 14)


class MockModel:
    def __init__(self):
        self.backbone = MockBackbone()
        self.rfam_low = MockRFAMModule()

    def forward(self, rgb, freq):
        return self.backbone.block_1(rgb)


class MockModelConst(MockModel):
    def __init__(self):
        super().__init__()
        self.rfam_low = MockRFAMConstModule()


class TestGenerateAttentionHeatmap:
    def test_returns_rgb_array(self):
        model = MockModelConst()
        image = torch.randn(3, 299, 299)
        freq_cue = torch.randn(3, 299, 299)
        heatmap = generate_attention_heatmap(model, image, freq_cue)
        assert isinstance(heatmap, np.ndarray)
        assert heatmap.ndim == 3
        assert heatmap.shape[2] == 3

    def test_heatmap_range_zero_to_one(self):
        model = MockModelConst()
        image = torch.randn(3, 64, 64)
        freq_cue = torch.randn(3, 64, 64)
        heatmap = generate_attention_heatmap(model, image, freq_cue)
        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0
