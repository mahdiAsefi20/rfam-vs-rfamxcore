import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image

from datasets.ff import FFppDataset

_MANIPULATIONS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


class _DummyTransform:
    def __call__(self, x):
        return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0


def _image(value):
    return np.full((50, 50, 3), value, dtype=np.uint8)


def _build_tree(tmpdir, pairs, frames):
    """Full FF++-style tree: for each video pair, all four manipulations.

    For frame ``f`` of video ``a`` there is exactly one fake per
    manipulation (1 real : 4 fake per frame).
    """
    root = os.path.join(tmpdir, "ffpp")
    files = {}
    for a, b in pairs:
        for f in frames:
            files[os.path.join("original", a, f)] = _image(255)
            files[os.path.join("original", b, f)] = _image(0)
            for manip in _MANIPULATIONS:
                for src, tgt in [(a, b), (b, a)]:
                    files[os.path.join(manip, f"{src}_{tgt}", f)] = _image(255)
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
    for rel, content in files.items():
        Image.fromarray(content).save(os.path.join(root, rel))

    split_json = os.path.join(tmpdir, "splits.json")
    with open(split_json, "w") as f:
        json.dump({"train": pairs, "test": [["2", "3"]]}, f)
    return root, split_json


def _dataset(root, split_json, split="train", balance=None, balance_aug=None):
    return FFppDataset(
        root=root,
        split_json=split_json,
        transform=_DummyTransform(),
        mode="rfam",
        manipulation="all",
        split=split,
        balance=balance,
        balance_aug=balance_aug,
    )


def _counts(ds):
    labels = [label for _, label in ds.imgs]
    return labels.count(0), labels.count(1)


def _frames_of(label, ds):
    frames = {}
    for path, lbl in ds.imgs:
        if lbl == label:
            fname = os.path.basename(path)
            frames.setdefault(fname, set()).add(os.path.basename(os.path.dirname(path)))
    return frames


class TestFFppBalance:
    def test_default_unbalanced_is_1_to_4(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(root, split)
            real, fake = _counts(ds)
            assert real == 4
            assert fake == 16
            assert fake == 4 * real

    def test_balance_gives_exact_1_to_1(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(root, split, balance={"real_duplicates": 2, "fake_keep_ratio": 0.5})
            real, fake = _counts(ds)
            assert real == 8
            assert fake == 8
            assert real == fake

    def test_reals_duplicated_exact_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(root, split, balance={"real_duplicates": 2, "fake_keep_ratio": 0.5})
            original = ds.imgs[0]
            assert len([e for e in ds.imgs if e == original]) == 2

    def test_each_frame_keeps_exactly_two_of_four_fakes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(root, split, balance={"real_duplicates": 2, "fake_keep_ratio": 0.5})
            fake_frames = _frames_of(1, ds)
            for fname, manip_dirs in fake_frames.items():
                assert len(manip_dirs) == 2, f"{fname} kept {len(manip_dirs)} manipulations"

    def test_seed_makes_drop_reproducible(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            balance = {"real_duplicates": 2, "fake_keep_ratio": 0.5, "seed": 7}
            ds_a = _dataset(root, split, balance=balance)
            ds_b = _dataset(root, split, balance=balance)
            assert ds_a.imgs == ds_b.imgs

    def test_no_balance_param_leaves_counts_unchanged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(root, split)
            real, fake = _counts(ds)
            assert (real, fake) == (4, 16)

    def test_balance_not_applied_to_test_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png", "f2.png"])
            ds = _dataset(
                root, split, split="test", balance={"real_duplicates": 2, "fake_keep_ratio": 0.5}
            )
            real, fake = _counts(ds)
            assert fake == 4 * real

    def test_truncated_frame_never_loses_all_fakes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png"])
            os.remove(
                os.path.join(root, "FaceSwap", "0_1", "f1.png")
            )
            ds = _dataset(root, split, balance={"real_duplicates": 2, "fake_keep_ratio": 0.5})
            fake_frames = _frames_of(1, ds)
            assert len(fake_frames["f1.png"]) == 2

    def test_extra_real_copies_augmented_by_balance_aug(self):
        class _FlipAug:
            def __call__(self, img):
                return Image.fromarray(np.array(img)[:, ::-1])

        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png"])
            ds = _dataset(
                root,
                split,
                balance={"real_duplicates": 2, "fake_keep_ratio": 0.5},
                balance_aug=_FlipAug(),
            )
            first = next(i for i in range(len(ds.imgs)) if i not in ds._balance_copy_indices)
            copy = next(iter(ds._balance_copy_indices))

            orig = np.array(Image.open(ds.imgs[first][0]))
            assert np.array_equal(np.array(ds._load_image(first)), orig)
            assert np.array_equal(np.array(ds._load_image(copy)), orig[:, ::-1])

    def test_copy_entry_returns_rfam_tuple(self):
        class _FlipAug:
            def __call__(self, img):
                return Image.fromarray(np.array(img)[:, ::-1])

        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], ["f1.png"])
            ds = _dataset(
                root,
                split,
                balance={"real_duplicates": 2, "fake_keep_ratio": 0.5},
                balance_aug=_FlipAug(),
            )
            copy = next(iter(ds._balance_copy_indices))
            rgb, freq, label, sim, path = ds[copy]
            assert label == 0.0
            assert torch.allclose(sim, torch.ones(25, 25))
