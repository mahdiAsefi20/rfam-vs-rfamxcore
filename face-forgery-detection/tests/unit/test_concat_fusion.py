import torch

from models.fusion.concat import ConcatFusion
from registry import FUSIONS


class TestConcatFusionOutputShape:
    def test_single_stream(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(2, 64, 16, 16), torch.randn(2, 1, 16, 16)),
        ]
        out = fusion.compute(streams)
        assert out.shape == (2, 64)

    def test_multiple_streams(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(2, 64, 16, 16), torch.randn(2, 1, 16, 16)),
            (torch.randn(2, 128, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 256, 4, 4), torch.randn(2, 1, 4, 4)),
        ]
        out = fusion.compute(streams)
        assert out.shape == (2, 64 + 128 + 256)

    def test_different_batch_sizes(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(4, 64, 16, 16), torch.randn(4, 1, 16, 16)),
            (torch.randn(4, 128, 8, 8), torch.randn(4, 1, 8, 8)),
        ]
        out = fusion.compute(streams)
        assert out.shape == (4, 64 + 128)

    def test_single_batch(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(1, 64, 16, 16), torch.randn(1, 1, 16, 16)),
        ]
        out = fusion.compute(streams)
        assert out.shape == (1, 64)


class TestConcatFusionAttention:
    def test_attention_applied_correctly(self):
        fusion = ConcatFusion()
        feat = torch.ones(2, 2, 4, 4)
        attn = torch.zeros(2, 1, 4, 4)
        streams = [(feat, attn)]
        out = fusion.compute(streams)
        expected = torch.zeros(2, 2)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_attention_scale_features(self):
        fusion = ConcatFusion()
        feat = torch.full((2, 2, 4, 4), 2.0)
        attn = torch.full((2, 1, 4, 4), 0.5)
        streams = [(feat, attn)]
        out = fusion.compute(streams)
        expected = torch.full((2, 2), 2.0 * 0.5)
        assert torch.allclose(out, expected, atol=1e-6)


class TestConcatFusionRegistry:
    def test_registered(self):
        cls = FUSIONS.get("concat")
        assert cls is ConcatFusion

    def test_is_plain_class(self):
        assert not issubclass(ConcatFusion, torch.nn.Module)
