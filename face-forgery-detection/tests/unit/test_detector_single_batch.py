"""Single/odd-batch safe hybrid forward (issue #4).

Uses a tiny stub backbone + real ConcatFusion/_AttentionBlock so the tests
stay fast on CPU while exercising the real truncation/split logic.
"""

import pytest
import torch
import torch.nn as nn

from models.detector import Detector
from models.fusion.concat import ConcatFusion


class _StubBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 728, 1)
        self.c2 = nn.Conv2d(728, 728, 1)
        self.c3 = nn.Conv2d(728, 2048, 1)

    def block_1(self, x):
        return self.c1(x)

    def block_2(self, x):
        return self.c2(x)

    def block_3(self, x):
        return self.c3(x)


def _make_model(seed=0):
    torch.manual_seed(seed)
    model = Detector(backbone=_StubBackbone(), fusion=ConcatFusion(),
                     mode="rfam_core", num_classes=2)
    model.eval()
    return model


def _inputs(batch, seed=123):
    g = torch.Generator().manual_seed(seed)
    rgb = torch.randn(batch, 3, 16, 16, generator=g)
    freq = torch.randn(batch, 3, 16, 16, generator=g)
    return rgb, freq


@pytest.mark.parametrize("batch", [1, 2, 3, 7, 8])
def test_single_path_one_logit_row_per_input(batch):
    model = _make_model()
    rgb, freq = _inputs(batch)
    with torch.no_grad():
        out = model(rgb, freq, doubled=False)
    assert out["logits"].shape == (batch, 2)
    assert torch.isfinite(out["logits"]).all()
    # view-splitting is skipped: feats alias the full batch, not halves
    assert out["feat_v1"].shape == (batch, 7008)
    assert out["feat_v2"].shape == (batch, 7008)
    assert torch.allclose(out["feat_v1"], out["feat_v2"])


def test_batch_1_no_longer_empty():
    model = _make_model()
    rgb, freq = _inputs(1)
    with torch.no_grad():
        out = model(rgb, freq, doubled=False)
    assert out["logits"].shape[0] == 1


def test_doubled_path_shapes_unchanged():
    model = _make_model()
    rgb, freq = _inputs(8)
    with torch.no_grad():
        out = model(rgb, freq, doubled=True)
    assert out["logits"].shape == (8, 2)
    assert out["feat_v1"].shape == (4, 7008)
    assert out["feat_v2"].shape == (4, 7008)


def test_doubled_default_is_legacy_byte_identical():
    # Default call must match explicit doubled=True and the legacy
    # even-truncation formula exactly (fixed seed).
    model = _make_model(seed=7)
    rgb, freq = _inputs(8, seed=99)
    with torch.no_grad():
        out_default = model(rgb.clone(), freq.clone())
        out_doubled = model(rgb.clone(), freq.clone(), doubled=True)
    assert torch.allclose(out_default["logits"], out_doubled["logits"])
    assert torch.allclose(out_default["feat_v1"], out_doubled["feat_v1"])
    assert torch.allclose(out_default["feat_v2"], out_doubled["feat_v2"])

    # Inline legacy reference: even truncation + half split.
    with torch.no_grad():
        streams = model._process_dual_stream(rgb, freq)
        feat = model.fusion.compute(streams)
        even_size = feat.shape[0] - (feat.shape[0] % 2)
        feat = feat[:even_size]
        ref_logits = model.head(feat)
    assert torch.allclose(out_default["logits"], ref_logits)


def test_doubled_true_preserves_legacy_odd_truncation():
    # Locks in that the train-path default is untouched: odd input with the
    # legacy flag still truncates (doubled train batches are always even in
    # practice, so this is a no-op there).
    model = _make_model()
    rgb, freq = _inputs(3)
    with torch.no_grad():
        out = model(rgb, freq, doubled=True)
    assert out["logits"].shape == (2, 2)
