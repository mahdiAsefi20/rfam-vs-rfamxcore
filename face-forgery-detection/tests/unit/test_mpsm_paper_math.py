import torch

from models.fusion.mpsm import MPSM


class TestMPSMPerScaleFusion:
    def test_fusion_is_a1_u1_plus_a2_u2(self):
        torch.manual_seed(0)
        mpsm = MPSM(k=5)
        low = [(torch.randn(1, 728, 14, 14), torch.rand(1, 1, 14, 14)) for _ in range(2)]
        mid = [(torch.randn(1, 728, 14, 14), torch.rand(1, 1, 14, 14)) for _ in range(2)]
        high = [(torch.randn(1, 2048, 7, 7), torch.rand(1, 1, 7, 7)) for _ in range(2)]
        streams = low + mid + high

        sim = mpsm.compute(streams)

        u_low = low[0][0] * low[0][1] + low[1][0] * low[1][1]
        u_mid = mid[0][0] * mid[0][1] + mid[1][0] * mid[1][1]
        u_high = high[0][0] * high[0][1] + high[1][0] * high[1][1]

        u_low = torch.nn.functional.interpolate(
            u_low, size=(7, 7), mode="bilinear", align_corners=False)
        u_mid = torch.nn.functional.interpolate(
            u_mid, size=(7, 7), mode="bilinear", align_corners=False)
        fused = torch.cat((u_low, u_mid, u_high), dim=1)
        padded = torch.nn.functional.pad(fused, (0, 3, 0, 3))
        patches = padded.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        patches_flat = patches.reshape(1, 25, -1)
        normalized = torch.nn.functional.normalize(patches_flat, p=2, dim=-1)
        expected = torch.bmm(normalized, normalized.transpose(1, 2))
        expected = (expected + 1) / 2

        assert torch.allclose(sim, expected, atol=1e-5)


class TestMPSMResizeDirection:
    def test_concat_spatial_size_equals_high_map_size(self):
        mpsm = MPSM(k=2)
        streams = [
            (torch.randn(2, 8, 30, 30), torch.rand(2, 1, 30, 30)),
            (torch.randn(2, 8, 30, 30), torch.rand(2, 1, 30, 30)),
            (torch.randn(2, 8, 20, 20), torch.rand(2, 1, 20, 20)),
            (torch.randn(2, 8, 20, 20), torch.rand(2, 1, 20, 20)),
            (torch.randn(2, 4, 5, 5), torch.rand(2, 1, 5, 5)),
            (torch.randn(2, 4, 5, 5), torch.rand(2, 1, 5, 5)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 4, 4)


class TestMPSMValueRange:
    def test_similarity_in_zero_to_one(self):
        mpsm = MPSM(k=5)
        streams = [
            (torch.randn(4, 728, 14, 14), torch.rand(4, 1, 14, 14)),
            (torch.randn(4, 728, 14, 14), torch.rand(4, 1, 14, 14)),
            (torch.randn(4, 728, 14, 14), torch.rand(4, 1, 14, 14)),
            (torch.randn(4, 728, 14, 14), torch.rand(4, 1, 14, 14)),
            (torch.randn(4, 2048, 7, 7), torch.rand(4, 1, 7, 7)),
            (torch.randn(4, 2048, 7, 7), torch.rand(4, 1, 7, 7)),
        ]
        sim = mpsm.compute(streams)
        assert sim.min() >= 0.0
        assert sim.max() <= 1.0 + 1e-5

    def test_identical_patches_produce_similarity_one(self):
        mpsm = MPSM(k=3)
        feat = torch.ones(2, 64, 12, 12)
        attn = torch.ones(2, 1, 12, 12)
        streams = [(feat, attn)] * 6
        sim = mpsm.compute(streams)
        assert sim.min() >= 0.99
