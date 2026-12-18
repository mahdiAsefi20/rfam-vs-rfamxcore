import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image

from datasets.ff import FFppDataset


class _DummyTransform:
    def __call__(self, x):
        return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0


def _image(value, size=50, block=None):
    img = np.full((size, size, 3), value, dtype=np.uint8)
    if block is not None:
        r0, c0, rh, cw = block
        img[r0 : r0 + rh, c0 : c0 + cw] = 0
    return img


def _standard_files():
    return {
        "original/1/frame_0001.png": _image(255),
        "original/0/frame_0001.png": _image(0),
        "Deepfakes/0_1/frame_0001.png": _image(255),
        "Deepfakes/1_0/frame_0001.png": _image(0),
    }


def _build_tree(tmpdir, pairs, files):
    root = os.path.join(tmpdir, "ffpp")
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
    for rel, content in files.items():
        Image.fromarray(content).save(os.path.join(root, rel))

    split_json = os.path.join(tmpdir, "splits.json")
    with open(split_json, "w") as f:
        json.dump({"train": pairs, "val": [], "test": []}, f)
    return root, split_json


def _dataset(root, split_json):
    return FFppDataset(
        root=root,
        split_json=split_json,
        transform=_DummyTransform(),
        mode="rfam",
        manipulation="DF",
    )


class TestFFppPairing:
    def test_fake_in_dir_a_b_pairs_with_real_of_a(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], _standard_files())
            ds = _dataset(root, split)

            fake_of_0 = os.path.join(root, "Deepfakes", "0_1", "frame_0001.png")
            assert ds._find_pair(fake_of_0, 1) == os.path.join(
                root, "original", "0", "frame_0001.png"
            )

    def test_fake_in_dir_b_a_pairs_with_real_of_b(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], _standard_files())
            ds = _dataset(root, split)

            fake_of_1 = os.path.join(root, "Deepfakes", "1_0", "frame_0001.png")
            assert ds._find_pair(fake_of_1, 1) == os.path.join(
                root, "original", "1", "frame_0001.png"
            )

    def test_real_pairs_with_a_fake_of_same_video(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, split = _build_tree(tmpdir, [["1", "0"]], _standard_files())
            ds = _dataset(root, split)

            real_0 = os.path.join(root, "original", "0", "frame_0001.png")
            assert ds._find_pair(real_0, 0) == os.path.join(
                root, "Deepfakes", "0_1", "frame_0001.png"
            )

            real_1 = os.path.join(root, "original", "1", "frame_0001.png")
            assert ds._find_pair(real_1, 0) == os.path.join(
                root, "Deepfakes", "1_0", "frame_0001.png"
            )

    def test_gt_similarity_uses_correct_source_frame(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = {
                "original/1/frame_0001.png": _image(255, block=(0, 0, 20, 20)),
                "original/0/frame_0001.png": _image(0),
                "Deepfakes/0_1/frame_0001.png": _image(0),
                "Deepfakes/1_0/frame_0001.png": _image(255, block=(0, 0, 20, 20)),
            }
            root, split = _build_tree(tmpdir, [["1", "0"]], files)
            ds = _dataset(root, split)

            fake_idx = next(i for i, (p, lbl) in enumerate(ds.imgs) if lbl == 1 and "1_0" in p)
            _, _, label, sim, _ = ds[fake_idx]
            assert label == 1.0
            assert torch.allclose(sim, torch.ones(25, 25))

    def test_real_with_truncated_fake_dir_degrades_to_no_manipulation(self):
        files = _standard_files()
        files["original/1/frame_0002.png"] = _image(255)
        files["Deepfakes/2_3/frame_0002.png"] = _image(255)
        files["original/2/frame_0002.png"] = _image(255)
        files["original/3/frame_0002.png"] = _image(0)
        root, split = _build_tree(tempfile.mkdtemp(), [["1", "0"], ["2", "3"]], files)
        ds = _dataset(root, split)

        real_1 = os.path.join(root, "original", "1", "frame_0002.png")
        assert ds._find_pair(real_1, 0) is None

        real_idx = next(i for i, (p, lbl) in enumerate(ds.imgs) if lbl == 0 and "frame_0002" in p)
        _, _, label, sim, _ = ds[real_idx]
        assert label == 0.0
        assert torch.allclose(sim, torch.ones(25, 25))

    def test_fake_without_original_is_dropped_from_split(self):
        files = _standard_files()
        files["Deepfakes/0_1/frame_0002.png"] = _image(255)
        root, split = _build_tree(tempfile.mkdtemp(), [["1", "0"]], files)
        ds = _dataset(root, split)

        assert all("frame_0002" not in p or lbl == 0 for p, lbl in ds.imgs)

        fake_of_1 = os.path.join(root, "Deepfakes", "0_1", "frame_0002.png")
        assert ds._find_pair(fake_of_1, 1) is None
