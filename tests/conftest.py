import pytest
import torch


@pytest.fixture
def random_rgb():
    return torch.randn(2, 3, 299, 299)


@pytest.fixture
def random_features():
    return torch.randn(2, 64, 37, 37)


@pytest.fixture
def rfam_config():
    return {
        "training_mode": "rfam",
        "backbone": {"name": "xception", "fc_in_features": 625},
        "fusion": {"name": "mpsm", "patch_size": 5},
        "attention": {"name": "rfam", "num_scales": 3},
        "dataset": {"name": "ffpp", "root": "/tmp", "quality": "c23"},
        "augmentation": {"name": "None", "two_transform": False},
        "training": {"lr": 0.001, "batch_size": 4, "epochs": 1, "amp": False},
        "loss": [{"name": "ce", "weight": 1.0, "real_weight": 4.0}],
    }


@pytest.fixture
def rfam_core_config():
    return {
        "training_mode": "rfam_core",
        "backbone": {"name": "xception", "fc_in_features": 3504},
        "fusion": {"name": "concat"},
        "attention": {"name": "rfam", "num_scales": 3},
        "dataset": {"name": "ffpp", "root": "/tmp", "quality": "c23"},
        "augmentation": {"name": "None", "two_transform": True},
        "training": {"lr": 0.001, "batch_size": 4, "epochs": 1, "amp": False},
        "loss": [
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": 0.1},
        ],
    }
