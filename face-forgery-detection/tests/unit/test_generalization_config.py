import tempfile
from pathlib import Path

import pytest

from config import load_config


def _write(text):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    f.write(text)
    f.close()
    return f.name


def _config(dataset_extra="", training_extra=""):
    return f"""
training_mode: rfam_core
backbone:
  name: xception
  fc_in_features: 3504
dataset:
  name: ffpp
  root: /data/FF++
{dataset_extra}
training:
  batch_size: 8
{training_extra}
augmentation:
  name: DFDC_selim
  two_transform: true
"""


def test_holdout_equal_to_manipulation_raises():
    path = _write(_config(dataset_extra=(
        "  manipulation: DF\n  holdout_manipulation: DF\n"
    )))
    try:
        with pytest.raises(ValueError, match="cannot equal"):
            load_config(path)
    finally:
        Path(path).unlink()


def test_unknown_holdout_raises():
    path = _write(_config(dataset_extra="  holdout_manipulation: nope\n"))
    try:
        with pytest.raises(ValueError, match="holdout_manipulation"):
            load_config(path)
    finally:
        Path(path).unlink()


def test_bad_selection_metric_raises():
    path = _write(_config(training_extra="  selection_metric: celebdf_auc\n"))
    try:
        with pytest.raises(ValueError, match="selection_metric"):
            load_config(path)
    finally:
        Path(path).unlink()


def test_bad_ema_decay_raises():
    path = _write(_config(training_extra="  ema_decay: 1.5\n"))
    try:
        with pytest.raises(ValueError, match="ema_decay"):
            load_config(path)
    finally:
        Path(path).unlink()


def test_ema_selection_without_ema_decay_raises():
    path = _write(_config(training_extra="  selection_metric: val_ema_auc\n"))
    try:
        with pytest.raises(ValueError, match="requires training.ema_decay"):
            load_config(path)
    finally:
        Path(path).unlink()


def test_ship_generalization_configs_validate():
    lomo = load_config("configs/rfam_core_lomo.yaml")
    assert lomo.dataset.holdout_manipulation == "DF"
    assert lomo.training.selection_metric == "val_auc"

    freq = load_config("configs/rfam_core_freq_ema.yaml")
    assert freq.frequency.signed is True
    assert freq.frequency.standardize is True
    assert freq.backbone.separate_stream_bn is True
    assert freq.training.ema_decay == 0.999
