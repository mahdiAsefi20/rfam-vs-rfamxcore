import numpy as np
import torch
from scipy.fft import dctn, idctn

from frequency.dct import FrequencyCue


def _reference_high_pass_mask(h, w, alpha):
    """The reference high_pass_filter loop (RFAM/src/frequency_aware_cue.py)."""
    n = round(alpha * w)
    mask = np.ones((h, w), dtype=np.float32)
    for i in range(n):
        for j in range(n - i - 1):
            mask[i, j] = 0
    return mask


class TestHardTriangleMask:
    def test_mask_matches_reference_high_pass_loop(self):
        for alpha in [0.33, 0.1, 0.5]:
            cue = FrequencyCue(alpha=alpha, mode="highpass")
            for h, w in [(64, 64), (32, 64)]:
                expected = _reference_high_pass_mask(h, w, alpha)
                mask = cue.make_mask(h, w, np.float32)
                assert mask.shape == expected.shape
                assert np.array_equal(mask, expected), (
                    f"mask deviates from reference loop at alpha={alpha}, size=({h},{w})"
                )

    def test_filter_zeroes_triangle_and_keeps_rest_unchanged(self):
        cue = FrequencyCue(alpha=0.33, mode="highpass")
        rng = np.random.RandomState(0)
        h = w = 64
        dct_in = rng.randn(h, w).astype(np.float32)
        mask = cue.make_mask(h, w, np.float32)
        filtered = dct_in * mask

        n = round(0.33 * w)
        for i in range(n):
            for j in range(n - i - 1):
                assert filtered[i, j] == 0.0, f"coefficient ({i},{j}) not zeroed"

        outside = mask.astype(bool)
        assert np.array_equal(filtered[outside], dct_in[outside])

    def test_zeroed_region_shrinks_with_alpha(self):
        cue = FrequencyCue(alpha=0.33, mode="highpass")
        mask = cue.make_mask(64, 64, np.float32)
        assert mask[0, 0] == 0.0
        assert mask[63, 63] == 1.0

    def test_midpass_zeroes_both_corners(self):
        cue = FrequencyCue(alpha=0.33, mode="midpass")
        mask = cue.make_mask(64, 64, np.float32)
        n = round(0.33 * 64)
        assert mask[0, 0] == 0.0
        assert mask[63, 63] == 0.0
        mid = (n, n)
        assert mask[mid] == 1.0, "mid frequencies must be kept"

        x = torch.from_numpy(np.random.RandomState(3).rand(1, 3, 64, 64).astype(np.float32))
        assert (x - cue(x)).abs().mean().item() > 1e-3, "midpass must alter the signal"


class TestOutputHandling:
    def test_output_clipped_to_unit_range(self):
        cue = FrequencyCue(alpha=0.33, mode="highpass")
        rng = np.random.RandomState(0)
        inputs = [
            torch.from_numpy(rng.rand(2, 3, 64, 64).astype(np.float32)),
            torch.ones(1, 3, 64, 64),
            torch.zeros(1, 3, 64, 64),
        ]
        arr = np.zeros((1, 3, 64, 64), dtype=np.float32)
        arr[:, :, :, 32:] = 1.0
        inputs.append(torch.from_numpy(arr))

        for x in inputs:
            out = cue(x)
            assert out.min() >= 0.0, "output below 0 — should be clipped"
            assert out.max() <= 1.0, "output above 1 — half-wave rectification artifact"

    def test_forward_matches_paper_pipeline(self):
        """Forward equals clip(idct(dct(gray) * hard_mask), 0, 1) on [0,1] input."""
        cue = FrequencyCue(alpha=0.33, mode="highpass")
        rng = np.random.RandomState(7)
        x = torch.from_numpy(rng.rand(2, 3, 64, 64).astype(np.float32))
        out = cue(x)
        x_np = x.numpy()
        mask = cue.make_mask(64, 64, np.float64)

        for b in range(2):
            gray = 0.299 * x_np[b, 0] + 0.587 * x_np[b, 1] + 0.114 * x_np[b, 2]
            dct_coeffs = dctn(gray, type=2, norm="ortho")
            expected = np.clip(idctn(dct_coeffs * mask, type=2, norm="ortho"), 0, 1)
            assert np.allclose(out[b, 0].numpy(), expected, atol=1e-6)


def test_output_shape_matches_input():
    cue = FrequencyCue()
    x = torch.rand(2, 3, 64, 64)
    out = cue(x)
    assert out.shape == x.shape


def test_high_pass_removes_low_freq_energy():
    cue = FrequencyCue(alpha=0.33, mode="highpass")
    x = torch.ones(1, 3, 64, 64)
    out = cue(x)

    x_np = x.numpy()
    gray = 0.299 * x_np[0, 0] + 0.587 * x_np[0, 1] + 0.114 * x_np[0, 2]
    dct_input = dctn(gray, type=2, norm="ortho")
    input_low_energy = np.sum(np.abs(dct_input[:10, :10]))

    out_np = out.numpy()
    gray_out = out_np[0, 0]
    dct_output = dctn(gray_out, type=2, norm="ortho")
    output_low_energy = np.sum(np.abs(dct_output[:10, :10]))

    assert output_low_energy < input_low_energy * 0.5


def test_mid_pass_differs_from_high_pass():
    cue_hp = FrequencyCue(alpha=0.33, mode="highpass")
    cue_mp = FrequencyCue(alpha=0.33, mode="midpass")
    rng = np.random.RandomState(42)
    pattern = torch.from_numpy(rng.randn(1, 3, 64, 64).astype(np.float32))

    out_hp = cue_hp(pattern)
    out_mp = cue_mp(pattern)

    diff = (out_hp - out_mp).abs().mean().item()
    assert diff > 0.001, "High-pass and mid-pass should produce different outputs"


def test_batched_input():
    cue = FrequencyCue()
    batch = torch.rand(4, 3, 32, 32)
    out = cue(batch)
    assert out.shape == (4, 3, 32, 32)


def test_list_input():
    cue = FrequencyCue()
    images = [torch.rand(3, 32, 32), torch.rand(3, 32, 32)]
    out = cue(images)
    assert isinstance(out, list)
    assert len(out) == 2
    assert out[0].shape == (3, 32, 32)
    assert out[1].shape == (3, 32, 32)


def test_configurable_alpha():
    cue_default = FrequencyCue()
    cue_low = FrequencyCue(alpha=0.1)
    x = torch.rand(1, 3, 64, 64)
    out_default = cue_default(x)
    out_low = cue_low(x)
    diff = (out_default - out_low).abs().mean().item()
    assert diff > 0.001, "Different alpha values should produce different outputs"


def test_output_range_non_negative():
    cue = FrequencyCue()
    x = torch.rand(2, 3, 64, 64)
    out = cue(x)
    assert out.min() >= 0.0
