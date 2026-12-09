"""`training.seed` must make a run repeatable, and `None` must stay a no-op.

Phase C, item C0.3. Without this, the "two seeds" claim cannot be defended,
because before this every run was unseeded outside the validation sampler.
"""

import random

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from trainer.common import seed_everything


def _cfg(seed):
    return OmegaConf.create({"training": {"seed": seed}})


def _seed_from(cfg):
    """Mirror the call site in ``train()``: read the config, then seed."""
    return seed_everything(cfg.training.get("seed", None))


def _draw():
    return (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )


def test_same_seed_repeats_all_streams():
    _seed_from(_cfg(7))
    first = _draw()
    _seed_from(_cfg(7))
    second = _draw()
    assert first == second


def test_different_seeds_give_different_streams():
    _seed_from(_cfg(1))
    first = float(torch.rand(1).item())
    _seed_from(_cfg(2))
    second = float(torch.rand(1).item())
    assert first != second


def test_none_is_a_noop():
    assert _seed_from(_cfg(None)) is None


def test_missing_key_is_a_noop():
    cfg = OmegaConf.create({"training": {"epochs": 12}})
    assert _seed_from(cfg) is None


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_returns_the_seed(seed):
    assert _seed_from(_cfg(seed)) == seed
