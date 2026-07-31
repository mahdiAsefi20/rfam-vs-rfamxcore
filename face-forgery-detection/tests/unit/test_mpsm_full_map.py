import torch

from models.fusion.mpsm import MPSM


def _rfam_streams(b, low=(728, 14, 14), mid=(728, 14, 14), high=(2048, 7, 7), device="cpu"):
    def stream(c, h, w):
        return (torch.randn(b, c, h, w, device=device),
                torch.rand(b, 1, h, w, device=device))
    return [
        stream(*low), stream(*low),
        stream(*mid), stream(*mid),
        stream(*high), stream(*high),
    ]


class TestMPSMFullMapShape:
    def test_full_map_shape_on_rfam_streams(self):
        mpsm = MPSM(k=5)
        streams = _rfam_streams(2)
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 25, 25)

    def test_full_map_shape_non_divisible_spatial_size(self):
        mpsm = MPSM(k=5)
        streams = _rfam_streams(2, low=(728, 18, 14), mid=(728, 14, 18), high=(2048, 9, 7))
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 25, 25)

    def test_full_map_shape_custom_k(self):
        mpsm = MPSM(k=3)
        streams = _rfam_streams(2, low=(728, 14, 14), mid=(728, 14, 14), high=(2048, 7, 7))
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 9, 9)

    def test_k_equals_one(self):
        mpsm = MPSM(k=1)
        streams = _rfam_streams(2, low=(728, 14, 14), mid=(728, 14, 14), high=(2048, 7, 7))
        sim = mpsm.compute(streams)
        assert sim.shape == (2, 1, 1)
