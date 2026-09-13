"""High-only consistency + staged weights + norm/batch options (issue #6).

Fast stub-backbone tests (no 299px Xception) except the frozen-BN test, which
needs real backbone BN modules. Covers external behavior only: shapes, loss
values vs hand computation, optimizer-step counts, BN train/eval state.
"""

import pytest
import torch
import torch.nn as nn

from losses.composite import LossComposite
from losses.consistency import ConsistencyCosLoss
from models.attention.rfam import _AttentionBlock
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


def _make_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    return Detector(backbone=_StubBackbone(), fusion=ConcatFusion(),
                    mode="rfam_core", num_classes=2, **kwargs)


def _inputs(batch, seed=123, size=16):
    g = torch.Generator().manual_seed(seed)
    rgb = torch.randn(batch, 3, size, size, generator=g)
    freq = torch.randn(batch, 3, size, size, generator=g)
    return rgb, freq


class TestHighLevelExposure:
    def test_doubled_exposes_high_mid_keys_with_expected_dims(self):
        model = _make_model()
        model.eval()
        rgb, freq = _inputs(8)
        with torch.no_grad():
            out = model(rgb, freq, doubled=True)
        # Full legacy vector unchanged.
        assert out["feat_v1"].shape == (4, 7008)
        assert out["feat_v2"].shape == (4, 7008)
        # High slice: 2 streams x 2048; mid slice: 2 x 728.
        assert out["feat_high_v1"].shape == (4, 4096)
        assert out["feat_high_v2"].shape == (4, 4096)
        assert out["feat_mid_v1"].shape == (4, 1456)
        assert out["feat_mid_v2"].shape == (4, 1456)
        assert out["logits"].shape == (8, 2)

    def test_single_path_aliases_high_mid(self):
        model = _make_model()
        model.eval()
        rgb, freq = _inputs(3)
        with torch.no_grad():
            out = model(rgb, freq, doubled=False)
        assert out["logits"].shape == (3, 2)
        assert out["feat_high_v1"].shape == (3, 4096)
        assert torch.allclose(out["feat_high_v1"], out["feat_high_v2"])
        assert torch.allclose(out["feat_mid_v1"], out["feat_mid_v2"])

    def test_doubled_odd_truncation_applies_to_all_levels(self):
        model = _make_model()
        model.eval()
        rgb, freq = _inputs(3)
        with torch.no_grad():
            out = model(rgb, freq, doubled=True)
        assert out["logits"].shape == (2, 2)
        assert out["feat_high_v1"].shape == (1, 4096)
        assert out["feat_mid_v1"].shape == (1, 1456)

    def test_high_mid_differ_from_full(self):
        # High/mid must be genuinely separate pooled levels, not aliases.
        model = _make_model()
        model.eval()
        rgb, freq = _inputs(4)
        with torch.no_grad():
            out = model(rgb, freq, doubled=True)
        assert out["feat_high_v1"].shape[1] != out["feat_v1"].shape[1]
        assert out["feat_mid_v1"].shape[1] != out["feat_v1"].shape[1]

    def test_head_still_uses_full_vector(self):
        model = _make_model()
        assert model.head.in_features == 7008


class TestConcatLevels:
    def test_compute_unchanged_full_shape(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(2, 64, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 64, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 128, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 128, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 256, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 256, 8, 8), torch.randn(2, 1, 8, 8)),
        ]
        assert fusion.compute(streams).shape == (2, 64 * 2 + 128 * 2 + 256 * 2)

    def test_compute_levels_splits(self):
        fusion = ConcatFusion()
        streams = [
            (torch.randn(2, 64, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 64, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 128, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 128, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 256, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 256, 8, 8), torch.randn(2, 1, 8, 8)),
        ]
        levels = fusion.compute_levels(streams)
        assert levels["low"].shape == (2, 128)
        assert levels["mid"].shape == (2, 256)
        assert levels["high"].shape == (2, 512)


class TestConsistencyRouting:
    def _outputs(self, high_same=True):
        torch.manual_seed(0)
        full_v1 = torch.randn(4, 16)
        full_v2 = torch.randn(4, 16)
        high = torch.randn(4, 8)
        mid = torch.randn(4, 6)
        out = {
            "logits": torch.randn(4, 2),
            "feat_v1": full_v1,
            "feat_v2": full_v2,
            "feat_mid_v1": mid,
            "feat_mid_v2": torch.randn(4, 6),
            "feat_high_v1": high,
            "feat_high_v2": high.clone() if high_same else torch.randn(4, 8),
        }
        return out

    def test_default_is_high_only(self):
        out = self._outputs(high_same=True)
        # Full differs but high identical -> default high-only loss is 0.
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels)
        assert torch.allclose(details["consistency_cos"], torch.tensor(0.0), atol=1e-6)
        # Sanity: full-vector loss on the same pair is non-zero.
        assert ConsistencyCosLoss()(out["feat_v1"], out["feat_v2"]) > 1e-4

    def test_default_high_matches_manual(self):
        out = self._outputs(high_same=False)
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 2.0},
        ])
        labels = torch.randint(0, 2, (4,))
        total, details = comp(out, labels)
        expected_high = ConsistencyCosLoss()(out["feat_high_v1"], out["feat_high_v2"])
        assert torch.allclose(details["consistency_cos"], expected_high)
        assert total >= 2.0 * expected_high

    def test_levels_full_uses_legacy_vector(self):
        out = self._outputs(high_same=True)
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0, "levels": "full"},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels)
        expected = ConsistencyCosLoss()(out["feat_v1"], out["feat_v2"])
        assert torch.allclose(details["consistency_cos"], expected)
        assert details["consistency_cos"] > 1e-4  # full differs

    def test_levels_mid(self):
        out = self._outputs()
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0, "levels": "mid"},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels)
        expected = ConsistencyCosLoss()(out["feat_mid_v1"], out["feat_mid_v2"])
        assert torch.allclose(details["consistency_cos"], expected)

    def test_staged_reproduces_reference_tradeoff(self):
        out = self._outputs(high_same=False)
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0,
             "levels": "staged", "mid_weight": 0.3, "high_weight": 0.7},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels)
        loss_fn = ConsistencyCosLoss()
        expected = 0.3 * loss_fn(out["feat_mid_v1"], out["feat_mid_v2"]) + \
            0.7 * loss_fn(out["feat_high_v1"], out["feat_high_v2"])
        assert torch.allclose(details["consistency_cos"], expected)

    def test_staged_defaults_are_03_07(self):
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0, "levels": "staged"},
        ])
        assert comp.consistency_cfg["consistency_cos"]["mid_weight"] == pytest.approx(0.3)
        assert comp.consistency_cfg["consistency_cos"]["high_weight"] == pytest.approx(0.7)

    def test_fallback_to_full_without_high_keys(self):
        # Old manually-crafted outputs (feat_v1/v2 only) behave as before.
        out = {"logits": torch.randn(4, 2),
               "feat_v1": torch.randn(4, 16), "feat_v2": torch.randn(4, 16)}
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels)
        expected = ConsistencyCosLoss()(out["feat_v1"], out["feat_v2"])
        assert torch.allclose(details["consistency_cos"], expected)

    def test_val_skips_consistency(self):
        out = self._outputs(high_same=False)
        comp = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
            {"name": "consistency_cos", "weight": 1.0},
        ])
        labels = torch.randint(0, 2, (4,))
        _, details = comp(out, labels, training=False)
        assert "consistency_cos" not in details
        assert "ce" in details

    def test_unknown_levels_rejected(self):
        with pytest.raises(ValueError):
            LossComposite([{"name": "consistency_cos", "weight": 1.0, "levels": "nope"}])


class TestAttentionWidth:
    def test_default_preserves_width(self):
        blk = _AttentionBlock(64)
        assert blk.conv1.in_channels == 128
        assert blk.conv1.out_channels == 64
        assert blk.conv2.in_channels == 64
        assert blk.bottleneck_ratio == 1

    def test_bottleneck_ablation_squeezes(self):
        blk = _AttentionBlock(64, bottleneck_ratio=4)
        assert blk.conv1.out_channels == 16
        assert blk.conv2.in_channels == 16
        assert blk.conv2.out_channels == 2
        u1 = torch.randn(2, 64, 8, 8)
        u2 = torch.randn(2, 64, 8, 8)
        a1, a2 = blk(u1, u2)
        assert a1.shape == (2, 1, 8, 8)
        assert a1.min() >= 0.0 and a1.max() <= 1.0

    def test_detector_wires_ratio(self):
        default = _make_model()
        assert default.rfam_low.conv1.out_channels == 728
        narrow = _make_model(seed=1, attention_bottleneck_ratio=2)
        assert narrow.rfam_low.conv1.out_channels == 364
        assert narrow.rfam_high.conv1.out_channels == 1024
        rgb, freq = _inputs(2)
        narrow.eval()
        with torch.no_grad():
            out = narrow(rgb, freq, doubled=False)
        assert out["logits"].shape == (2, 2)

    def test_invalid_ratio_rejected(self):
        with pytest.raises(ValueError):
            _AttentionBlock(64, bottleneck_ratio=0)


class TestTrainerBatchNormOptions:
    def _loader(self, n=8, batch=4):
        from torch.utils.data import DataLoader, Dataset

        class _D(Dataset):
            def __len__(self):
                return n

            def __getitem__(self, idx):
                torch.manual_seed(idx)
                return torch.randn(3, 16, 16), torch.randn(3, 16, 16), float(idx % 2)

        return DataLoader(_D(), batch_size=batch, shuffle=False)

    def test_accum_defaults_to_one(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer
        model = _make_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        loader = self._loader()
        t = RFAMxCORETrainer(model=model, train_loader=loader, val_loader=loader,
                             optimizer=opt, loss_composite=comp,
                             config={"training": {"amp": False}})
        assert t.accum_steps == 1
        assert t.freeze_early_bn_blocks == 0

    def test_accum_halves_optimizer_steps(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer
        for accum, expected_steps in [(1, 4), (2, 2), (4, 1)]:
            model = _make_model(seed=accum)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            steps = {"n": 0}
            orig_step = opt.step

            def counting_step(*a, **k):
                steps["n"] += 1
                return orig_step(*a, **k)

            opt.step = counting_step
            comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
            loader = self._loader(n=8, batch=2)  # 4 batches
            t = RFAMxCORETrainer(
                model=model, train_loader=loader, val_loader=loader,
                optimizer=opt, loss_composite=comp,
                config={"training": {"amp": False, "accum_steps": accum}})
            t.train_epoch(epoch=0)
            assert steps["n"] == expected_steps, f"accum={accum}"

    def test_accum_remainder_steps_at_epoch_end(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer
        model = _make_model()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        steps = {"n": 0}
        orig_step = opt.step

        def counting_step(*a, **k):
            steps["n"] += 1
            return orig_step(*a, **k)

        opt.step = counting_step
        comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        loader = self._loader(n=6, batch=2)  # 3 batches, accum 2 -> 2 steps
        t = RFAMxCORETrainer(
            model=model, train_loader=loader, val_loader=loader,
            optimizer=opt, loss_composite=comp,
            config={"training": {"amp": False, "accum_steps": 2}})
        metrics = t.train_epoch(epoch=0)
        assert steps["n"] == 2
        assert metrics["loss"] > 0

    def test_frozen_early_bn_stays_eval_without_grad(self):
        from models.backbones.xception import XceptionBackbone
        from models.detector import Detector as RealDetector
        from trainer.rfam_core_trainer import RFAMxCORETrainer
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        model = RealDetector(backbone=backbone, fusion=ConcatFusion(),
                             mode="rfam_core", num_classes=2)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        loader = self._loader()
        t = RFAMxCORETrainer(
            model=model, train_loader=loader, val_loader=loader,
            optimizer=opt, loss_composite=comp,
            config={"training": {"amp": False, "freeze_early_bn_blocks": 1}})
        assert len(t._frozen_bns) > 0
        assert not model.backbone.bn1.training
        assert model.backbone.bn1.weight.requires_grad is False
        # train() must not unfreeze early BNs.
        t.train_epoch(epoch=0)
        assert not model.backbone.bn1.training
        # Attention BNs stay live.
        assert model.rfam_low.bn.training

    def test_no_freeze_keeps_bn_live(self):
        from models.backbones.xception import XceptionBackbone
        from models.detector import Detector as RealDetector
        from trainer.rfam_core_trainer import RFAMxCORETrainer
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        model = RealDetector(backbone=backbone, fusion=ConcatFusion(),
                             mode="rfam_core", num_classes=2)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        loader = self._loader()
        t = RFAMxCORETrainer(
            model=model, train_loader=loader, val_loader=loader,
            optimizer=opt, loss_composite=comp,
            config={"training": {"amp": False}})
        t.train_epoch(epoch=0)
        assert model.backbone.bn1.training


class TestConfigCompat:
    def test_old_loss_entry_without_levels_still_works(self):
        comp = LossComposite([{"name": "consistency_cos", "weight": 2.0}])
        assert comp.consistency_cfg["consistency_cos"]["levels"] == "high"
        out = {"logits": torch.randn(2, 2),
               "feat_v1": torch.randn(2, 8), "feat_v2": torch.randn(2, 8)}
        _, details = comp(out, torch.randint(0, 2, (2,)))
        assert "consistency_cos" in details

    def test_registry_names_unchanged(self):
        from registry import LOSSES
        assert LOSSES.get("consistency_cos") is ConsistencyCosLoss

    def test_validate_rejects_bad_options(self):
        from config import validate_config
        base = {
            "training_mode": "rfam_core",
            "backbone": {"name": "xception"},
            "dataset": {"name": "ffpp"},
            "training": {"accum_steps": 0},
            "augmentation": {"two_transform": True},
        }
        with pytest.raises(ValueError):
            validate_config(base)

    def test_validate_accepts_legacy_without_new_keys(self):
        from config import validate_config
        cfg = {
            "training_mode": "rfam_core",
            "backbone": {"name": "xception"},
            "dataset": {"name": "ffpp"},
            "training": {},
            "augmentation": {"two_transform": True},
            "loss": [{"name": "ce", "weight": 1.0}],
        }
        validate_config(cfg)  # must not raise
