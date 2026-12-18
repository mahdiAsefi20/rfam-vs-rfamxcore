"""End-to-end smoke test for the Phase A/B training wiring.

Runs one real ``train()`` epoch on a tiny synthetic FF++ tree with a stub
backbone.  It exercises the parts that unit tests cannot: LOMO hold-out
exclusion + hold-out loader, signed/standardized frequency cue, EMA updates,
EMA validation, and EMA-based checkpoint selection.
"""

import json
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

import src.train as train_module
from registry import BACKBONES


class _StubTrainBackbone(torch.nn.Module):
    """Cheap 1x1-conv stand-in with the real channel widths."""

    def __init__(self, fc_in_features=3504, num_classes=2, pretrained=False, **kwargs):
        super().__init__()
        # Stride 32 keeps the 299px pipeline cheap on CPU.
        self.c1 = torch.nn.Conv2d(3, 728, 1, stride=32)
        self.c2 = torch.nn.Conv2d(728, 728, 1)
        self.c3 = torch.nn.Conv2d(728, 2048, 1)

    def block_1(self, x):
        return self.c1(x)

    def block_2(self, x):
        return self.c2(x)

    def block_3(self, x):
        return self.c3(x)


if "stub_train" not in BACKBONES.list():
    BACKBONES.register("stub_train")(_StubTrainBackbone)


def _write_ffpp(root):
    rng = np.random.RandomState(0)
    pairs = [["a", "b"], ["c", "d"]]
    for a, b in pairs:
        for vid in (a, b):
            os.makedirs(os.path.join(root, "original", vid), exist_ok=True)
            for frame in range(2):
                arr = rng.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr).save(
                    os.path.join(root, "original", vid, f"{frame:06d}.png")
                )
        for manipulation in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
            for src, tgt in ((a, b), (b, a)):
                directory = os.path.join(root, manipulation, f"{src}_{tgt}")
                os.makedirs(directory, exist_ok=True)
                for frame in range(2):
                    arr = rng.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(
                        os.path.join(directory, f"{frame:06d}.png")
                    )
    split_dir = os.path.join(root, "split")
    os.makedirs(split_dir, exist_ok=True)
    for name in ("val.json", "test.json"):
        with open(os.path.join(split_dir, name), "w") as handle:
            json.dump(pairs, handle)
    return os.path.join(split_dir, "val.json")


def _config(root, val_json, checkpoint_dir, stats_path):
    return OmegaConf.create({
        "training_mode": "rfam_core",
        "backbone": {"name": "stub_train", "fc_in_features": 3504},
        "attention": {"name": "rfam", "num_scales": 3, "bottleneck_ratio": 1},
        "fusion": {"name": "concat"},
        "frequency": {
            "alpha": 0.33,
            "mode": "highpass",
            "signed": True,
            "signed_clip": 3.0,
            "standardize": True,
            "stats_path": stats_path,
            "filter_bank": False,
        },
        "loss": [
            {
                "name": "focal",
                "weight": 1.0,
                "gamma": 2.0,
                "real_weight": 1.0,
                "fake_weight": 1.0,
            },
        ],
        "dataset": {
            "name": "ffpp",
            "root": root,
            "quality": "c23",
            "manipulation": "all",
            "holdout_manipulation": "DF",
            "split_json": val_json,
            "val_split_json": val_json,
        },
        "augmentation": {
            "name": "None",
            "two_transform": True,
            "norm": "imagenet",
        },
        "optimizer": {"lr": 0.001, "weight_decay": 0.0},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "sampler": "random",
            "accum_steps": 1,
            "num_workers": 0,
            "patience": 50,
            "amp": False,
            "log_interval": 1000,
            "checkpoint_dir": checkpoint_dir,
            "save_interval": 5,
            "ema_decay": 0.9,
            "selection_metric": "val_ema_auc",
        },
        "mlflow": {"experiment_name": "smoke_generalization"},
    })


def test_train_wires_holdout_frequency_and_ema(tmp_path, monkeypatch):
    root = str(tmp_path / "ffpp")
    val_json = _write_ffpp(root)
    checkpoint_dir = str(tmp_path / "checkpoints")
    stats_path = str(tmp_path / "frequency_stats.json")
    with open(stats_path, "w") as handle:
        json.dump({"mean": [0.0, 0.0, 0.0], "std": [0.05, 0.05, 0.05], "count": 1}, handle)

    monkeypatch.setattr(train_module, "_MLFLOW_AVAILABLE", False)
    cfg = _config(root, val_json, checkpoint_dir, stats_path)

    train_module.train(cfg)

    checkpoints = [p for p in os.listdir(checkpoint_dir) if p.endswith(".pth")]
    assert "last.pth" in checkpoints
    assert any(name.startswith("best_") for name in checkpoints)

    last = torch.load(
        os.path.join(checkpoint_dir, "last.pth"), map_location="cpu", weights_only=False
    )
    assert "ema" in last
    assert last["ema_updates"] > 0
    assert last["selection_metric"] == "val_ema_auc"
    assert "val_ema_auc" in last
    assert "lomo_metrics" in last
    assert last["lomo_metrics"]["frame_auc"] >= 0.0
    assert last["freq_stats"]["mean"] == [0.0, 0.0, 0.0]
    assert last["freq_stats"]["std"] == pytest.approx([0.05, 0.05, 0.05])
