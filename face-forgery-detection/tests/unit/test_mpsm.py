import torch

from models.fusion.mpsm import MPSM
from registry import FUSIONS


def _streams(b, shapes=((728, 14, 14), (728, 14, 14), (728, 14, 14),
                        (728, 14, 14), (2048, 7, 7), (2048, 7, 7))):
    return [
        (torch.randn(b, c, h, w), torch.rand(b, 1, h, w)) for c, h, w in shapes
    ]


class TestMPSMOutputShape:
    def test_output_shape_default_k(self):
        mpsm = MPSM(k=5)
        sim = mpsm.compute(_streams(2))
        assert sim.shape == (2, 25, 25)

    def test_output_shape_custom_k(self):
        mpsm = MPSM(k=3)
        sim = mpsm.compute(_streams(2))
        assert sim.shape == (2, 9, 9)

    def test_output_shape_single_pair(self):
        mpsm = MPSM(k=4)
        sim = mpsm.compute(_streams(2, ((128, 16, 16), (128, 16, 16))))
        assert sim.shape == (2, 16, 16)

    def test_output_shape_different_resolutions(self):
        mpsm = MPSM(k=5)
        shapes = ((64, 28, 28), (64, 28, 28), (128, 14, 14), (128, 14, 14),
                  (256, 7, 7), (256, 7, 7))
        sim = mpsm.compute(_streams(2, shapes))
        assert sim.shape == (2, 25, 25)


class TestMPSMValueRange:
    def test_cosine_range_zero_to_one(self):
        mpsm = MPSM(k=5)
        sim = mpsm.compute(_streams(4))
        assert sim.min() >= 0.0
        assert sim.max() <= 1.0 + 1e-5

    def test_identical_inputs_high_similarity(self):
        mpsm = MPSM(k=3)
        feat = torch.ones(2, 64, 12, 12)
        attn = torch.ones(2, 1, 12, 12)
        sim = mpsm.compute([(feat, attn)] * 6)
        assert sim.min() >= 0.99


class TestMPSMPatchPartitioning:
    def test_number_of_patches(self):
        mpsm = MPSM(k=5)
        feat = torch.randn(1, 64, 32, 32)
        attn = torch.randn(1, 1, 32, 32)
        sim = mpsm.compute([(feat, attn)] * 6)
        assert sim.shape[-1] == 25
        assert sim.shape[-2] == 25

    def test_k_equals_one(self):
        mpsm = MPSM(k=1)
        sim = mpsm.compute(_streams(2))
        assert sim.shape == (2, 1, 1)


class TestMPSMRegistry:
    def test_registered(self):
        cls = FUSIONS.get("mpsm")
        assert cls is MPSM

    def test_is_plain_class(self):
        assert not issubclass(MPSM, torch.nn.Module)

    def test_no_parameters(self):
        mpsm = MPSM(k=5)
        assert not hasattr(mpsm, "parameters")
