"""Issue #5: frequency-before-augmentation + independent norm + RGB-only flag.

The frequency cue must be built from the CLEAN image first, with the same
geometric augmentation replayed jointly on RGB and frequency so both streams
stay aligned. The frequency stream gets its own normalization, and RGB-only
mode must train/eval end-to-end.
"""

import importlib.util
import os
import sys
import tempfile

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms.functional import to_pil_image, to_tensor

from datasets.base_dataset import BaseDataset
from frequency.dct import FrequencyCue
from transforms.augmentations import get_normalize
from transforms.two_transform import TwoTransform

_SIZE = 32


def _asymmetric_image(size=_SIZE, seed=0):
    rng = np.random.RandomState(seed)
    arr = rng.randint(0, 255, (size, size, 3), dtype=np.uint8)
    arr[:, : size // 2] = (arr[:, : size // 2].astype(int) // 4).astype(np.uint8)
    arr[:, size // 2 :] = (200 + arr[:, size // 2 :].astype(int) // 5).astype(np.uint8)
    return Image.fromarray(arr)


def _write_images(tmpdir, n=2):
    paths = []
    for i in range(n):
        path = os.path.join(tmpdir, f"img{i}.png")
        _asymmetric_image(seed=i).save(path)
        paths.append(path)
    return paths


def _make_ds(paths, **kwargs):
    kwargs.setdefault("root", os.path.dirname(paths[0]))
    kwargs.setdefault("split_json", "")
    kwargs.setdefault("mode", "rfam_core")
    ds = BaseDataset(**kwargs)
    ds.imgs = [[p, float(i % 2)] for i, p in enumerate(paths)]
    return ds


def _flip_transform(p=1.0):
    return T.Compose([T.Resize(_SIZE), T.RandomHorizontalFlip(p=p), T.ToTensor()])


def _identity_cue():
    class _Identity:
        def __call__(self, x):
            return x

    return _Identity()


class TestFrequencyBeforeAugmentation:
    def test_flip_freq_matches_augmented_clean_freq(self):
        """aug(F(clean)) allclose dataset freq; F(aug(I)) is the old order."""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            cue = FrequencyCue(alpha=0.33, mode="highpass")
            ds = _make_ds(paths, transform=_flip_transform(p=1.0), freq_cue=cue)
            rgb, freq, _ = ds[0]

            clean = to_tensor(_asymmetric_image(seed=0))
            assert torch.equal(rgb, clean.flip(-1))

            expected = to_tensor(
                to_pil_image(cue(clean).clamp(0.0, 1.0)).transpose(Image.FLIP_LEFT_RIGHT)
            )
            assert torch.allclose(freq, expected, atol=1e-6)

    def test_no_flip_keeps_clean_freq(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            cue = FrequencyCue(alpha=0.33, mode="highpass")
            ds = _make_ds(paths, transform=_flip_transform(p=0.0), freq_cue=cue)
            rgb, freq, _ = ds[0]

            clean = to_tensor(_asymmetric_image(seed=0))
            assert torch.equal(rgb, clean)
            # Only the uint8 PIL round-trip separates freq from the clean cue.
            assert torch.allclose(freq, cue(clean), atol=1e-2)

    def test_rgb_and_freq_share_stochastic_geometry(self):
        import random

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            cue = FrequencyCue(alpha=0.33, mode="highpass")
            ds = _make_ds(paths, transform=_flip_transform(p=0.5), freq_cue=cue)
            random.seed(1234)
            np.random.seed(1234)
            torch.manual_seed(1234)
            rgb, freq, _ = ds[0]

            clean = to_tensor(_asymmetric_image(seed=0))
            freq_clean = cue(clean)
            roundtrip = to_tensor(to_pil_image(freq_clean.clamp(0.0, 1.0)))
            if torch.equal(rgb, clean.flip(-1)):
                expected = roundtrip.flip(-1)
            else:
                assert torch.equal(rgb, clean)
                expected = roundtrip
            assert torch.allclose(freq, expected, atol=1e-6)

    def test_two_transform_views_stay_paired(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            cue = FrequencyCue(alpha=0.33, mode="highpass")
            ds = _make_ds(
                paths,
                transform=TwoTransform(_flip_transform(p=1.0)),
                freq_cue=cue,
            )
            rgb, freq, _ = ds[0]
            assert isinstance(rgb, tuple) and isinstance(freq, tuple)
            assert len(rgb) == 2 and len(freq) == 2

            clean = to_tensor(_asymmetric_image(seed=0))
            expected = to_tensor(
                to_pil_image(cue(clean).clamp(0.0, 1.0)).transpose(Image.FLIP_LEFT_RIGHT)
            )
            for rgb_view, freq_view in zip(rgb, freq):
                assert torch.equal(rgb_view, clean.flip(-1))
                assert torch.allclose(freq_view, expected, atol=1e-6)


class TestIndependentFreqNorm:
    def test_freq_uses_own_normalization(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            transform = T.Compose([T.Resize(_SIZE), T.ToTensor()])
            ds = _make_ds(
                paths,
                transform=transform,
                freq_cue=_identity_cue(),
                normalize=get_normalize("imagenet"),
                freq_normalize=get_normalize("0.5"),
            )
            rgb, freq, _ = ds[0]
            clean = to_tensor(_asymmetric_image(seed=0))
            assert torch.allclose(rgb, get_normalize("imagenet")(clean))
            assert torch.allclose(freq, get_normalize("0.5")(clean))
            assert not torch.allclose(rgb, freq)

    def test_default_freq_norm_matches_rgb_norm(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir)
            transform = T.Compose([T.Resize(_SIZE), T.ToTensor()])
            normalize = get_normalize("imagenet")
            ds = _make_ds(
                paths,
                transform=transform,
                freq_cue=_identity_cue(),
                normalize=normalize,
            )
            rgb, freq, _ = ds[0]
            assert torch.allclose(rgb, freq)


class _ExplodingCue:
    def __call__(self, x):
        raise AssertionError("freq cue must not run in RGB-only mode")


class TestRGBOnly:
    def test_rgb_only_freq_equals_rgb(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir, n=2)
            ds = _make_ds(
                paths,
                transform=_flip_transform(p=1.0),
                freq_cue=_ExplodingCue(),
                normalize=get_normalize("imagenet"),
                rgb_only=True,
            )
            rgb, freq, label = ds[0]
            assert len((rgb, freq, label)) == 3
            assert torch.equal(rgb, freq)

    def test_rgb_only_rfam_tuple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            real_dir = os.path.join(tmpdir, "real")
            fake_dir = os.path.join(tmpdir, "fake")
            os.makedirs(real_dir)
            os.makedirs(fake_dir)
            for i in range(2):
                _asymmetric_image(seed=i).save(os.path.join(real_dir, f"f{i}.png"))
                _asymmetric_image(seed=i + 10).save(os.path.join(fake_dir, f"f{i}.png"))
            ds = BaseDataset(
                root=tmpdir,
                split_json="",
                transform=_flip_transform(p=1.0),
                freq_cue=_ExplodingCue(),
                normalize=get_normalize("imagenet"),
                mode="rfam",
                rgb_only=True,
            )
            ds.imgs = [
                [os.path.join(real_dir, "f0.png"), 0],
                [os.path.join(fake_dir, "f0.png"), 1],
            ]
            ds._build_filename_index()
            rgb, freq, label, sim, path = ds[0]
            assert isinstance(sim, torch.Tensor)
            assert isinstance(path, str)
            assert torch.equal(rgb, freq)

    def test_rgb_only_end_to_end_smoke(self):
        import torch.nn as nn
        from torch.utils.data import DataLoader

        from losses.composite import LossComposite
        from models.detector import Detector
        from models.fusion.concat import ConcatFusion
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        class _TinyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.block_1 = nn.Conv2d(3, 728, 1)
                self.block_2 = nn.Conv2d(728, 728, 1)
                self.block_3 = nn.Conv2d(728, 2048, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _write_images(tmpdir, n=4)
            transform = T.Compose([T.Resize(_SIZE), T.ToTensor()])
            ds = _make_ds(
                paths,
                transform=transform,
                freq_cue=None,
                normalize=get_normalize("imagenet"),
                rgb_only=True,
            )
            loader = DataLoader(ds, batch_size=4, shuffle=False)

            model = Detector(
                backbone=_TinyBackbone(),
                fusion=ConcatFusion(),
                mode="rfam_core",
                num_classes=2,
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            loss_composite = LossComposite([{"name": "ce", "weight": 1.0}])
            trainer = RFAMxCORETrainer(
                model=model,
                train_loader=loader,
                val_loader=loader,
                optimizer=optimizer,
                loss_composite=loss_composite,
                config={"training": {"amp": False}},
            )
            train_metrics = trainer.train_epoch(0)
            val_metrics = trainer.validate(0)
            assert np.isfinite(train_metrics["loss"])
            assert np.isfinite(val_metrics["loss"])
            assert 0.0 <= val_metrics["auc"] <= 1.0


class TestTrainWiring:
    @staticmethod
    def _load_entrypoint():
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "train.py"
        )
        path = os.path.normpath(path)
        spec = importlib.util.spec_from_file_location("ff_entrypoint_train", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["ff_entrypoint_train"] = module
        spec.loader.exec_module(module)
        return module

    def test_build_transforms_backward_compatible(self):
        train_module = self._load_entrypoint()
        cfg = OmegaConf.create({"augmentation": {"name": "None"}})
        transform, normalize, freq_normalize, rgb_only = train_module._build_transforms(cfg)
        assert rgb_only is False
        probe = torch.rand(3, 16, 16)
        assert torch.allclose(normalize(probe.clone()), freq_normalize(probe.clone()))

    def test_build_transforms_independent_freq_norm_and_rgb_only(self):
        train_module = self._load_entrypoint()
        cfg = OmegaConf.create(
            {
                "augmentation": {"name": "None", "norm": "imagenet", "freq_norm": "0.5"},
                "rgb_only": True,
            }
        )
        transform, normalize, freq_normalize, rgb_only = train_module._build_transforms(cfg)
        assert rgb_only is True
        probe = torch.rand(3, 16, 16)
        assert not torch.allclose(normalize(probe.clone()), freq_normalize(probe.clone()))

    def test_build_dataset_forwards_rgb_only(self):
        train_module = self._load_entrypoint()

        captured = {}

        class _StubDataset:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.imgs = []

        orig = train_module.FFppDataset
        train_module.FFppDataset = _StubDataset
        try:
            cfg = OmegaConf.create(
                {
                    "training_mode": "rfam_core",
                    "dataset": {"root": "/tmp", "split_json": "/tmp/s.json"},
                }
            )
            train_module._build_dataset(
                cfg,
                transform=None,
                normalize=None,
                freq_cue=object(),
                freq_normalize=None,
                rgb_only=True,
                split="train",
            )
        finally:
            train_module.FFppDataset = orig
        assert captured["rgb_only"] is True
        assert captured["freq_cue"] is None
