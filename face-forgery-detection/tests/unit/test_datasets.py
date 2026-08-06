import json
import os
import tempfile

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from datasets.base_dataset import BaseDataset, make_mask, make_similarity_map
from datasets.celeb_df import CelebDFDataset
from datasets.ff import FFppDataset
from registry import DATASETS


class _DummyTransform:
    def __call__(self, x):
        return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0


class _DummyFreqCue:
    def __call__(self, x):
        return x.flip(0)


class _RecordingFreqCue:
    def __init__(self):
        self.seen = None

    def __call__(self, x):
        self.seen = x
        return x.flip(0)


class TestMakeMaskAndSimilarityMap:
    def test_make_mask_real_label_returns_zeros(self):
        forged = np.zeros((10, 10, 3), dtype=np.uint8)
        source = np.zeros((10, 10, 3), dtype=np.uint8)
        mask = make_mask(forged, source, label=0)
        assert mask.shape == (10, 10)
        assert mask.sum() == 0

    def test_make_mask_fake_label_detects_diff(self):
        forged = np.ones((10, 10, 3), dtype=np.uint8) * 255
        source = np.zeros((10, 10, 3), dtype=np.uint8)
        mask = make_mask(forged, source, label=1)
        assert mask.shape == (10, 10)
        assert mask.sum() > 0

    def test_make_similarity_map_shape(self):
        mask = np.random.randint(0, 2, (100, 100)).astype(np.float32)
        sim = make_similarity_map(mask, k=5)
        assert sim.shape == (25, 25)

    def test_similarity_map_range(self):
        mask = np.zeros((100, 100), dtype=np.float32)
        sim = make_similarity_map(mask, k=5)
        assert sim.min() >= 0.0
        assert sim.max() <= 1.0

    def test_identical_patches_gives_one(self):
        mask = np.ones((100, 100), dtype=np.float32)
        sim = make_similarity_map(mask, k=5)
        assert np.allclose(sim, 1.0)


class TestBaseDataset:
    def _make_test_images(self, directory, count=4):
        paths = []
        for i in range(count):
            path = os.path.join(directory, f"frame_{i:04d}.png")
            Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)).save(path)
            paths.append(path)
        return paths

    def test_rfam_mode_returns_5_tuple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            real_dir = os.path.join(tmpdir, "real")
            fake_dir = os.path.join(tmpdir, "fake")
            os.makedirs(real_dir)
            os.makedirs(fake_dir)
            real_paths = self._make_test_images(real_dir, 2)
            fake_paths = self._make_test_images(fake_dir, 2)
            for rp, fp in zip(real_paths, fake_paths):
                os.rename(fp, os.path.join(fake_dir, os.path.basename(rp)))

            ds = BaseDataset(root=tmpdir, split_json="", transform=_DummyTransform(), mode="rfam")
            ds.imgs = [[p, 0] for p in real_paths] + [
                [os.path.join(fake_dir, os.path.basename(p)), 1] for p in fake_paths[:1]
            ]
            ds._build_filename_index()

            item = ds[0]
            assert len(item) == 5
            rgb, freq, label, sim, path = item
            assert isinstance(rgb, torch.Tensor)
            assert isinstance(freq, torch.Tensor)
            assert isinstance(label, float)
            assert isinstance(sim, torch.Tensor)
            assert isinstance(path, str)

    def test_rfam_core_mode_returns_3_tuple(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir)
            paths = self._make_test_images(img_dir, 2)

            ds = BaseDataset(
                root=tmpdir, split_json="", transform=_DummyTransform(), mode="rfam_core"
            )
            ds.imgs = [[p, 0] for p in paths]
            ds._build_filename_index()

            item = ds[0]
            assert len(item) == 3
            rgb, freq, label = item
            assert isinstance(rgb, torch.Tensor)
            assert isinstance(freq, torch.Tensor)
            assert isinstance(label, float)

    def test_freq_cue_applied(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir)
            paths = self._make_test_images(img_dir, 1)

            ds = BaseDataset(
                root=tmpdir,
                split_json="",
                transform=_DummyTransform(),
                freq_cue=_DummyFreqCue(),
                mode="rfam_core",
            )
            ds.imgs = [[p, 0] for p in paths]
            ds._build_filename_index()

            rgb, freq, _ = ds[0]
            assert not torch.allclose(rgb, freq)

    def test_freq_cue_sees_un_normalized_view_and_same_normalize(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir)
            paths = self._make_test_images(img_dir, 1)

            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            cue = _RecordingFreqCue()
            ds = BaseDataset(
                root=tmpdir,
                split_json="",
                transform=_DummyTransform(),
                freq_cue=cue,
                normalize=normalize,
                mode="rfam_core",
            )
            ds.imgs = [[p, 0] for p in paths]
            ds._build_filename_index()

            rgb, freq, _ = ds[0]
            seen = cue.seen
            assert seen is not None
            assert seen.max() <= 1.0, "cue input must be the [0,1] pre-normalization view"
            assert not torch.allclose(seen, rgb), "rgb must be the normalized view"

            assert torch.allclose(rgb, normalize(seen))
            assert torch.allclose(freq, normalize(seen.flip(0))), (
                "freq must be normalized with the same mean/std as RGB"
            )

    def test_len(self):
        ds = BaseDataset(root="", split_json="", mode="rfam_core")
        ds.imgs = [("a.png", 0), ("b.png", 1)]
        assert len(ds) == 2

    def test_paired_lookup_fails_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir)
            paths = self._make_test_images(img_dir, 1)

            ds = BaseDataset(root=tmpdir, split_json="", transform=_DummyTransform(), mode="rfam")
            ds.imgs = [[p, 0] for p in paths]
            ds._build_filename_index()

            with pytest.raises(FileNotFoundError, match="No paired image found"):
                ds[0]

    def test_no_input_calls(self):
        import inspect

        source = inspect.getsource(BaseDataset.__getitem__)
        assert "input(" not in source


class TestFFppDataset:
    def test_registered(self):
        assert DATASETS.get("ffpp") is FFppDataset

    def test_loads_from_json_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "ffpp")
            orig0 = os.path.join(root, "original", "0")
            orig1 = os.path.join(root, "original", "1")
            manips = os.path.join(root, "Deepfakes", "0_1")
            manips_rev = os.path.join(root, "Deepfakes", "1_0")
            for d in (orig0, orig1, manips, manips_rev):
                os.makedirs(d)
            for d, value in ((orig0, 128), (orig1, 128), (manips, 255), (manips_rev, 255)):
                Image.fromarray(np.ones((50, 50, 3), dtype=np.uint8) * value).save(
                    os.path.join(d, "frame_0001.png")
                )

            split_json = os.path.join(tmpdir, "splits.json")
            with open(split_json, "w") as f:
                json.dump({"train": [["0", "1"]], "val": [], "test": []}, f)

            ds = FFppDataset(
                root=root,
                split_json=split_json,
                transform=_DummyTransform(),
                mode="rfam_core",
                quality="c23",
                manipulation="all",
            )
            assert len(ds) > 0

    def test_quality_levels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = os.path.join(tmpdir, "ffpp")
            orig0 = os.path.join(root, "original", "0")
            orig1 = os.path.join(root, "original", "1")
            manips = os.path.join(root, "Face2Face", "0_1")
            manips_rev = os.path.join(root, "Face2Face", "1_0")
            for d in (orig0, orig1, manips, manips_rev):
                os.makedirs(d)
            for d, value in ((orig0, 128), (orig1, 128), (manips, 255), (manips_rev, 255)):
                Image.fromarray(np.ones((50, 50, 3), dtype=np.uint8) * value).save(
                    os.path.join(d, "frame_0001.png")
                )

            split_json = os.path.join(tmpdir, "splits.json")
            with open(split_json, "w") as f:
                json.dump({"train": [["0", "1"]], "val": [], "test": []}, f)

            ds = FFppDataset(
                root=root,
                split_json=split_json,
                transform=_DummyTransform(),
                mode="rfam_core",
                quality="c23",
            )
            assert len(ds) > 0

    def test_manipulation_types(self):
        for manip in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = os.path.join(tmpdir, "ffpp")
                orig0 = os.path.join(root, "original", "0")
                orig1 = os.path.join(root, "original", "1")
                manips_dir = os.path.join(root, manip, "0_1")
                manips_rev = os.path.join(root, manip, "1_0")
                for d in (orig0, orig1, manips_dir, manips_rev):
                    os.makedirs(d)
                for d, value in ((orig0, 128), (orig1, 128), (manips_dir, 255), (manips_rev, 255)):
                    Image.fromarray(np.ones((50, 50, 3), dtype=np.uint8) * value).save(
                        os.path.join(d, "frame_0001.png")
                    )

                split_json = os.path.join(tmpdir, "splits.json")
                with open(split_json, "w") as f:
                    json.dump({"train": [["0", "1"]], "val": [], "test": []}, f)

                ds = FFppDataset(
                    root=root,
                    split_json=split_json,
                    transform=_DummyTransform(),
                    mode="rfam_core",
                    manipulation=manip,
                )
                assert len(ds) > 0


class TestCelebDFDataset:
    def test_registered(self):
        assert DATASETS.get("celebdf") is CelebDFDataset

    def test_constructs_without_split_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_dir = os.path.join(tmpdir, "YouTube_real", "real_0")
            os.makedirs(video_dir)
            Image.fromarray(np.ones((50, 50, 3), dtype=np.uint8) * 128).save(
                os.path.join(video_dir, "frame_0001.png")
            )
            with open(os.path.join(tmpdir, "List_of_testing_videos.txt"), "w") as f:
                f.write("0 real_0")

            ds = CelebDFDataset(root=tmpdir, transform=_DummyTransform(), mode="rfam_core")
            assert len(ds) > 0
