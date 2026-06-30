import numpy as np
import torch
from scipy.fft import dctn

from frequency.dct import FrequencyCue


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
