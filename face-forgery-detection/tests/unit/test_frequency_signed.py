import os
import tempfile

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from datasets.base_dataset import BaseDataset
from frequency.dct import FrequencyCue
from frequency.stats import compute_frequency_stats, load_frequency_stats, save_frequency_stats


def _image(seed=0, size=32):
    rng = np.random.RandomState(seed)
    arr = rng.randint(0, 255, (size, size, 3), dtype=np.uint8)
    arr[:, size // 2:] = 255 - arr[:, size // 2:]
    return Image.fromarray(arr)


def _transform():
    return transforms.Compose([transforms.Resize(32), transforms.ToTensor()])


def test_signed_cue_preserves_negative_residual():
    cue = FrequencyCue(alpha=0.33, signed=True)
    x = _transform()(_image())
    out = cue(x)
    assert out.min() < 0.0, "signed cue must not half-wave rectify"
    assert out.max() <= 3.0


def test_default_cue_still_unit_range():
    cue = FrequencyCue(alpha=0.33)
    out = cue(_transform()(_image()))
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_signed_dataset_uses_augmented_view_directly():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "img.png")
        _image().save(path)
        cue = FrequencyCue(alpha=0.33, signed=True)
        ds = BaseDataset(
            root=tmpdir,
            split_json="",
            transform=_transform(),
            freq_cue=cue,
            mode="rfam_core",
        )
        ds.imgs = [[path, 0]]

        rgb, freq, _ = ds[0]
        expected = cue(_transform()(_image()))
        # No normalization and no PIL round-trip in this configuration.
        assert torch.allclose(freq, expected, atol=1e-6)
        assert freq.min() < 0.0
        assert torch.equal(rgb, _transform()(_image()))


def test_compute_and_cache_frequency_stats():
    with tempfile.TemporaryDirectory() as tmpdir:
        paths = []
        for i in range(4):
            path = os.path.join(tmpdir, f"{i}.png")
            _image(seed=i).save(path)
            paths.append(path)
        ds = BaseDataset(
            root=tmpdir,
            split_json="",
            transform=_transform(),
            freq_cue=FrequencyCue(alpha=0.33, signed=True),
            mode="rfam_core",
        )
        ds.imgs = [[p, i % 2] for i, p in enumerate(paths)]

        mean, std, count = compute_frequency_stats(ds, num_samples=4, seed=0)
        assert len(mean) == len(std) == 3
        assert count > 0
        assert all(np.isfinite(mean))
        assert all(np.isfinite(std))

        stats_path = os.path.join(tmpdir, "stats.json")
        save_frequency_stats(stats_path, mean, std, count)
        loaded = load_frequency_stats(stats_path)
        assert loaded is not None
        assert np.allclose(loaded["mean"], mean)
        assert np.allclose(loaded["std"], std)
