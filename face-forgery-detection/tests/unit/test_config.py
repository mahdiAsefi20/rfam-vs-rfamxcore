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
    assert cfg_core.loss[0].real_weight == 1.0
    assert cfg_core.loss[0].fake_weight == 1.0


def test_ship_rfam_config_triple_balance_raises():
    # configs/rfam.yaml still combines dataset balance with real_weight=4.0,
    # which is the forbidden triple under the default stratified sampler.
    # It needs its own single-rule fix; the guard must flag it loudly.
    with pytest.raises(ValueError, match="Triple balancing"):
        load_config("configs/rfam.yaml")


def _balancing_config(sampler=None, balance=True, real_weight=None, fake_weight=None):
    lines = [
        "training_mode: rfam_core",
        "backbone:",
        "  name: xception",
        "  fc_in_features: 3504",
        "dataset:",
        "  name: ffpp",
        "  root: /data/FF++",
    ]
    if balance:
        lines += [
            "  balance:",
            "    real_duplicates: 2",
            "    fake_keep_ratio: 0.5",
            "    seed: 42",
        ]
    lines += [
        "training:",
        "  lr: 0.001",
        "  batch_size: 8",
    ]
    if sampler is not None:
        lines.append(f"  sampler: {sampler}")
    lines += [
        "augmentation:",
        "  name: DFDC_selim",
        "  two_transform: true",
        "loss:",
        "  - name: ce",
        "    weight: 1.0",
    ]
    if real_weight is not None:
        lines.append(f"    real_weight: {real_weight}")
    if fake_weight is not None:
        lines.append(f"    fake_weight: {fake_weight}")
    return "\n".join(lines) + "\n"


def test_triple_combination_raises():
    config_path = _write_config(_balancing_config(real_weight=4.0))
    try:
        with pytest.raises(ValueError, match="Triple balancing"):
            load_config(config_path)
    finally:
        Path(config_path).unlink()


def test_triple_combination_explicit_sampler_raises():
    config_path = _write_config(_balancing_config(sampler="stratified", real_weight=4.0))
    try:
        with pytest.raises(ValueError, match="Triple balancing"):
            load_config(config_path)
    finally:
        Path(config_path).unlink()


def test_stratified_balance_neutral_weights_validate():
    config_path = _write_config(_balancing_config(real_weight=1.0, fake_weight=1.0))
    try:
        cfg = load_config(config_path)
        assert cfg.loss[0].real_weight == 1.0
        assert cfg.loss[0].fake_weight == 1.0
    finally:
        Path(config_path).unlink()


def test_stratified_omitted_weights_validate():
    # Omitted weights resolve to neutral in the stratified entrypoint, so no
    # triple balancing can arise from defaults.
    config_path = _write_config(_balancing_config())
    try:
        cfg = load_config(config_path)
        assert "real_weight" not in cfg.loss[0]
    finally:
        Path(config_path).unlink()


def test_stratified_weights_without_balance_validate():
    # Explicit non-neutral weights are allowed when dataset balance is off:
    # explicit config wins, and at most one other mechanism applies.
    config_path = _write_config(_balancing_config(balance=False, real_weight=4.0))
    try:
        cfg = load_config(config_path)
        assert cfg.loss[0].real_weight == 4.0
    finally:
        Path(config_path).unlink()


def test_random_sampler_triple_combination_validates():
    # Unstratified batches keep the legacy (4, 1) weights alongside dataset
    # balance without triggering the guard.
    config_path = _write_config(_balancing_config(sampler="random", real_weight=4.0))
    try:
        cfg = load_config(config_path)
        assert cfg.training.sampler == "random"
    finally:
        Path(config_path).unlink()


def test_unknown_sampler_raises():
    config_path = _write_config(_balancing_config(sampler="balanced"))
    try:
        with pytest.raises(ValueError, match="sampler"):
            load_config(config_path)
    finally:
        Path(config_path).unlink()
