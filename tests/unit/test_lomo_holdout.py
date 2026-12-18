import json
import os
import tempfile

import numpy as np
import pytest
import torch
from PIL import Image

from datasets.ff import FFppDataset, resolve_manipulations


class _DummyTransform:
    def __call__(self, x):
        return torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255.0


def _make_ffpp(root):
    os.makedirs(os.path.join(root, "original", "a"))
    Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(
        os.path.join(root, "original", "a", "000001.png")
    )
    for manipulation in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
        for pair in ("a_b", "b_a"):
            path = os.path.join(root, manipulation, pair)
            os.makedirs(path, exist_ok=True)
            Image.fromarray(np.full((16, 16, 3), 255, dtype=np.uint8)).save(
                os.path.join(path, "000001.png")
            )


def _dataset(root, **kwargs):
    split_json = os.path.join(root, "split.json")
    with open(split_json, "w") as f:
        json.dump([["a", "b"]], f)
    return FFppDataset(
        root=root,
        split_json=split_json,
        transform=_DummyTransform(),
        mode="rfam_core",
        **kwargs,
    )


def test_resolve_manipulations_aliases_and_all():
    assert resolve_manipulations("all") == [
        "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"
    ]
    assert resolve_manipulations("DF") == ["Deepfakes"]
    assert resolve_manipulations("Face2Face") == ["Face2Face"]
    with pytest.raises(ValueError, match="Unknown FF\\+\\+ manipulation"):
        resolve_manipulations("nope")


def test_exclude_removes_holdout_from_train_split():
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_ffpp(tmpdir)
        ds = _dataset(tmpdir, manipulation="all", exclude_manipulation="DF")
        fake_paths = [p for p, label in ds.imgs if label == 1]
        assert fake_paths
        assert all("Deepfakes" not in p for p in fake_paths)
        assert {os.path.basename(os.path.dirname(os.path.dirname(p))) for p in fake_paths} == {
            "Face2Face", "FaceSwap", "NeuralTextures"
        }


def test_holdout_only_dataset_keeps_just_the_fold():
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_ffpp(tmpdir)
        ds = _dataset(tmpdir, manipulation="DF", exclude_manipulation=None)
        fake_paths = [p for p, label in ds.imgs if label == 1]
        assert fake_paths
        assert all("Deepfakes" in p for p in fake_paths)
        assert any(label == 0 for _, label in ds.imgs)


def test_excluding_every_requested_manipulation_raises():
    with tempfile.TemporaryDirectory() as tmpdir:
        _make_ffpp(tmpdir)
        with pytest.raises(ValueError, match="removes every requested"):
            _dataset(tmpdir, manipulation="DF", exclude_manipulation="DF")
