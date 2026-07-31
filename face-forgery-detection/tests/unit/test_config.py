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


def _write_config(yaml_text):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    f.write(yaml_text)
    f.close()
    return f.name


def test_rfam_core_without_two_transform_raises():
    config_yaml = """
training_mode: rfam_core
backbone:
  name: xception
  fc_in_features: 3504
dataset:
  name: ffpp
  root: /data/FF++
training:
  lr: 0.001
  batch_size: 8
augmentation:
  name: DFDC_selim
  two_transform: false
"""
    config_path = _write_config(config_yaml)
    try:
        with pytest.raises(ValueError, match="two_transform"):
            load_config(config_path)
    finally:
        Path(config_path).unlink()


def test_rfam_core_without_augmentation_section_raises():
    config_yaml = """
training_mode: rfam_core
backbone:
  name: xception
  fc_in_features: 3504
dataset:
  name: ffpp
  root: /data/FF++
training:
  lr: 0.001
  batch_size: 8
"""
    config_path = _write_config(config_yaml)
    try:
        with pytest.raises(ValueError, match="two_transform"):
            load_config(config_path)
    finally:
        Path(config_path).unlink()


def test_rfam_core_with_two_transform_validates():
    config_yaml = """
training_mode: rfam_core
backbone:
  name: xception
  fc_in_features: 3504
dataset:
  name: ffpp
  root: /data/FF++
training:
  lr: 0.001
  batch_size: 8
augmentation:
  name: DFDC_selim
  two_transform: true
"""
    config_path = _write_config(config_yaml)
    try:
        cfg = load_config(config_path)
        assert cfg.augmentation.two_transform is True
    finally:
        Path(config_path).unlink()


def test_rfam_mode_without_two_transform_unaffected():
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
augmentation:
  name: None
  two_transform: false
"""
    config_path = _write_config(config_yaml)
    try:
        cfg = load_config(config_path)
        assert cfg.training_mode == "rfam"
    finally:
        Path(config_path).unlink()


def test_ship_configs_validate():
    cfg_core = load_config("configs/rfam_core.yaml")
    assert cfg_core.training_mode == "rfam_core"
    assert cfg_core.augmentation.two_transform is True
    assert cfg_core.loss[0].name == "ce"
    assert cfg_core.loss[0].real_weight == 4.0

    cfg_rfam = load_config("configs/rfam.yaml")
    assert cfg_rfam.training_mode == "rfam"
