import tempfile
from pathlib import Path

import pytest

from config import load_config


def test_load_config_with_overrides():
    config_yaml = """
training_mode: rfam
backbone:
  name: xception
  fc_in_features: 625
dataset:
  name: ffpp
  root: /data/FF++
training:
  lr: 0.001
  batch_size: 16
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(config_yaml)
        config_path = f.name
    cfg = load_config(config_path, overrides=["training.lr=0.0001", "training.batch_size=8"])
    assert cfg.training_mode == "rfam"
    assert cfg.backbone.name == "xception"
    assert cfg.training.lr == 0.0001
    assert cfg.training.batch_size == 8
    Path(config_path).unlink()


def test_config_missing_required_field():
    config_yaml = """
training_mode: rfam
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(config_yaml)
        config_path = f.name
    with pytest.raises(ValueError, match="backbone"):
        load_config(config_path)
    Path(config_path).unlink()
