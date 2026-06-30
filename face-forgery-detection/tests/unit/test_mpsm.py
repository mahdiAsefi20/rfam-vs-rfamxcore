import torch

from models.fusion.mpsm import MPSM
from registry import FUSIONS


class TestMPSMOutputShape:
    def test_output_shape_default_k(self):
        mpsm = MPSM(k=5)
        streams = [
            (torch.randn(2, 728, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 728, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 728, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 728, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 2048, 7, 7), torch.randn(2, 1, 7, 7)),
            (torch.randn(2, 2048, 7, 7), torch.randn(2, 1, 7, 7)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 5, 5)

    def test_output_shape_custom_k(self):
        mpsm = MPSM(k=3)
        streams = [
            (torch.randn(2, 728, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 2048, 7, 7), torch.randn(2, 1, 7, 7)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 3, 3)

    def test_output_shape_single_stream(self):
        mpsm = MPSM(k=4)
        streams = [
            (torch.randn(2, 128, 16, 16), torch.randn(2, 1, 16, 16)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 4, 4)

    def test_output_shape_different_resolutions(self):
        mpsm = MPSM(k=5)
        streams = [
            (torch.randn(2, 64, 28, 28), torch.randn(2, 1, 28, 28)),
            (torch.randn(2, 128, 14, 14), torch.randn(2, 1, 14, 14)),
            (torch.randn(2, 256, 7, 7), torch.randn(2, 1, 7, 7)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 5, 5)


class TestMPSMValueRange:
    def test_cosine_range_zero_to_one(self):
        mpsm = MPSM(k=5)
        streams = [
            (torch.randn(4, 728, 14, 14), torch.randn(4, 1, 14, 14)),
            (torch.randn(4, 2048, 7, 7), torch.randn(4, 1, 7, 7)),
        ]
        sim = mpsm.compute(streams)
        assert sim.min() >= 0.0
        assert sim.max() <= 1.0

    def test_identical_inputs_high_similarity(self):
        mpsm = MPSM(k=3)
        feat = torch.ones(2, 64, 12, 12)
        attn = torch.ones(2, 1, 12, 12)
        streams = [(feat, attn)]
        sim = mpsm.compute(streams)
        assert sim.min() >= 0.99


class TestMPSMPatchPartitioning:
    def test_number_of_patches(self):
        mpsm = MPSM(k=5)
        feat = torch.randn(1, 64, 32, 32)
        attn = torch.randn(1, 1, 32, 32)
        streams = [(feat, attn)]
        sim = mpsm.compute(streams)
        assert sim.shape[-1] == 5
        assert sim.shape[-2] == 5

    def test_k_equals_one(self):
        mpsm = MPSM(k=1)
        streams = [
            (torch.randn(2, 64, 16, 16), torch.randn(2, 1, 16, 16)),
        ]
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 1, 1)


class TestMPSMRegistry:
    def test_registered(self):
        cls = FUSIONS.get("mpsm")
        assert cls is MPSM

    def test_is_plain_class(self):
        assert not issubclass(MPSM, torch.nn.Module)

    def test_no_parameters(self):
        mpsm = MPSM(k=5)
        assert not hasattr(mpsm, "parameters")
