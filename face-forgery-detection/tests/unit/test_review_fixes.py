"""Code-review findings (spec #1 review pass): param groups, feature norms,
config exposure, alias removal, fallback warning, helper dedupes."""

import warnings

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

# NOTE: `src.train` (not plain `train`) — the deprecated root train.py shadows
# the module name under pytest's sys.path layout.
from src.train import (
    _apply_linear_warmup,
    _build_optimizer,
    _build_scheduler,
    _restore_legacy_lr,
    _warmup_epochs,
)
from tests.unit.stub_backbone import StubBackbone


def _detector(**kwargs):
    from models.detector import Detector
    from models.fusion.concat import ConcatFusion

    torch.manual_seed(0)
    return Detector(backbone=StubBackbone(), fusion=ConcatFusion(),
                    mode="rfam_core", num_classes=2, **kwargs)


def _opt_cfg(**overrides):
    base = {"lr": 0.001, "weight_decay": 0.0001}
    base.update(overrides)
    return OmegaConf.create({"optimizer": base, "training": {}})


class TestParamGroups:
    def test_default_single_group_preserves_legacy(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg())
        assert len(opt.param_groups) == 1
        assert opt.param_groups[0]["lr"] == pytest.approx(0.001)

    def test_head_mult_splits_backbone_vs_head(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg(head_lr_mult=5.0))
        assert len(opt.param_groups) == 2
        backbone_n = sum(p.numel() for p in model.backbone.parameters())
        head_n = sum(p.numel() for p in model.parameters()) - backbone_n
        assert sum(p.numel() for p in opt.param_groups[0]["params"]) == backbone_n
        assert sum(p.numel() for p in opt.param_groups[1]["params"]) == head_n
        assert opt.param_groups[0]["lr"] == pytest.approx(0.001)
        assert opt.param_groups[1]["lr"] == pytest.approx(0.005)
        # Every model param is covered exactly once.
        got = {id(p) for g in opt.param_groups for p in g["params"]}
        want = {id(p) for p in model.parameters()}
        assert got == want


class TestWarmupScheduler:
    def test_default_is_legacy_steplr(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg())
        sched = _build_scheduler(opt, _opt_cfg())
        assert type(sched).__name__ == "StepLR"
        assert _warmup_epochs(_opt_cfg()) == 0

    def test_warmup_ramps_then_matches_base(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg(head_lr_mult=2.0))
        base_lrs = [g["lr"] for g in opt.param_groups]
        assert _apply_linear_warmup(opt, base_lrs, 0, 2) is True
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0005)
        assert opt.param_groups[1]["lr"] == pytest.approx(0.001)
        assert _apply_linear_warmup(opt, base_lrs, 1, 2) is True
        assert opt.param_groups[0]["lr"] == pytest.approx(0.001)
        assert opt.param_groups[1]["lr"] == pytest.approx(0.002)
        # Warmup over: no-op, scheduler-owned LRs untouched.
        assert _apply_linear_warmup(opt, base_lrs, 2, 2) is False
        assert opt.param_groups[0]["lr"] == pytest.approx(0.001)

    def test_resume_past_warmup_does_not_replay(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg(warmup_epochs=2))
        before = [g["lr"] for g in opt.param_groups]
        assert _apply_linear_warmup(opt, before, 5, 2) is False
        assert [g["lr"] for g in opt.param_groups] == before

    def test_zero_warmup_is_noop(self):
        model = _detector()
        opt = _build_optimizer(model, _opt_cfg())
        before = [g["lr"] for g in opt.param_groups]
        assert _apply_linear_warmup(opt, before, 0, 0) is False
        assert [g["lr"] for g in opt.param_groups] == before

    def test_optimizer_validation(self):
        from config import validate_config

        def _cfg(optimizer):
            return {
                "training_mode": "rfam_core",
                "backbone": {"name": "xception"},
                "dataset": {"name": "ffpp"},
                "training": {},
                "augmentation": {"two_transform": True},
                "optimizer": optimizer,
            }

        validate_config(_cfg({"head_lr_mult": 1.0, "warmup_epochs": 0}))
        with pytest.raises(ValueError, match="head_lr_mult"):
            validate_config(_cfg({"head_lr_mult": 0}))
        with pytest.raises(ValueError, match="warmup_epochs"):
            validate_config(_cfg({"warmup_epochs": -1}))


class TestResumeScheduler:
    """Resuming must not restart the StepLR counter (pre-fix checkpoints)."""

    @staticmethod
    def _opt(lr=2e-4):
        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([param], lr=lr)
        return opt, [g["lr"] for g in opt.param_groups]

    @pytest.mark.parametrize(
        "start_epoch,expected_lr",
        [(0, 2e-4), (5, 2e-4), (9, 2e-4), (10, 1e-4), (16, 1e-4), (20, 5e-5), (25, 5e-5)],
    )
    def test_legacy_restore_matches_absolute_schedule(self, start_epoch, expected_lr):
        opt, base_lrs = self._opt()
        sched = _build_scheduler(opt, _opt_cfg(), start_epoch=start_epoch)
        _restore_legacy_lr(opt, base_lrs, sched, start_epoch)
        assert opt.param_groups[0]["lr"] == pytest.approx(expected_lr)
        assert sched.last_epoch == start_epoch

    def test_legacy_restore_decays_on_absolute_multiples(self):
        opt, base_lrs = self._opt()
        sched = _build_scheduler(opt, _opt_cfg(), start_epoch=16)
        _restore_legacy_lr(opt, base_lrs, sched, 16)
        # Step at the end of each epoch, like ``train`` does before checkpointing.
        used = {}
        for epoch in range(16, 31):
            used[epoch] = opt.param_groups[0]["lr"]  # LR used *during* the epoch
            sched.step()
        assert used[19] == pytest.approx(1e-4)  # before the epoch-20 boundary
        assert used[20] == pytest.approx(5e-5)  # decayed at absolute epoch 20
        assert used[29] == pytest.approx(5e-5)
        assert sched.last_epoch == 31


class _CoreDataset(Dataset):
    def __init__(self, size=8):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        torch.manual_seed(idx)
        return torch.randn(3, 16, 16), torch.randn(3, 16, 16), float(idx % 2)


def _core_trainer(model=None):
    from losses.composite import LossComposite
    from trainer.rfam_core_trainer import RFAMxCORETrainer

    model = model or _detector()
    loader = DataLoader(_CoreDataset(), batch_size=4, shuffle=False)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
    return RFAMxCORETrainer(
        model=model, train_loader=loader, val_loader=loader,
        optimizer=opt, loss_composite=comp,
        config={"training": {"amp": False}},
    )


class TestFeatureNorms:
    def test_mean_feature_norm_prefers_views(self):
        from trainer.common import mean_feature_norm

        out = {
            "feat_v1": torch.ones(4, 8),
            "feat_v2": torch.ones(4, 8) * 3.0,
            "logits": torch.zeros(4, 2),
        }
        assert mean_feature_norm(out) == pytest.approx((8 ** 0.5 + 3 * 8 ** 0.5) / 2)
        assert mean_feature_norm({"logits": torch.ones(2, 2)}) == pytest.approx(2 ** 0.5)
        assert mean_feature_norm({}) == 0.0

    def test_core_trainer_logs_feat_norm_train_and_val(self, capsys):
        trainer = _core_trainer()
        train_metrics = trainer.train_epoch(epoch=0)
        val_metrics = trainer.validate(epoch=0)
        for metrics in (train_metrics, val_metrics):
            assert "feat_norm" in metrics
            assert metrics["feat_norm"] > 0
            assert all(v >= 0 for v in [metrics["feat_norm"]])
        out = capsys.readouterr().out
        assert out.count("feat_norm=") >= 2  # train + val summaries

    def test_rfam_trainer_logs_feat_norm_train_and_val(self):
        from losses.composite import LossComposite
        from models.backbones.xception import XceptionBackbone
        from models.detector import Detector
        from models.fusion.mpsm import MPSM
        from trainer.rfam_trainer import RFAMTrainer

        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        model = Detector(backbone=backbone, fusion=MPSM(k=5), mode="rfam", num_classes=2)

        class _D(Dataset):
            def __len__(self):
                return 8

            def __getitem__(self, idx):
                return (torch.randn(3, 299, 299), torch.randn(3, 299, 299),
                        float(idx % 2), torch.rand(25, 25), f"/p/{idx}.png")

        loader = DataLoader(_D(), batch_size=4, shuffle=False)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        comp = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        trainer = RFAMTrainer(
            model=model, train_loader=loader, val_loader=loader,
            optimizer=opt, loss_composite=comp, config={"training": {"amp": False}},
        )
        assert trainer.train_epoch(epoch=0)["feat_norm"] > 0
        assert trainer.validate(epoch=0)["feat_norm"] > 0


class TestAliasRemoval:
    def test_removed_aliases_fail_fast(self):
        from config import validate_config

        def _cfg(training):
            return {
                "training_mode": "rfam_core",
                "backbone": {"name": "xception"},
                "dataset": {"name": "ffpp"},
                "training": training,
                "augmentation": {"two_transform": True},
            }

        with pytest.raises(ValueError, match="accum_steps"):
            validate_config(_cfg({"gradient_accumulation_steps": 2}))
        with pytest.raises(ValueError, match="freeze_early_bn_blocks"):
            validate_config(_cfg({"freeze_early_norm_blocks": 1}))
        with pytest.raises(ValueError, match="val_sampler_seed"):
            validate_config(_cfg({"train_sampler_seed": 7}))
        # Canonical keys still validate.
        validate_config(_cfg({"accum_steps": 2, "freeze_early_bn_blocks": 1,
                              "val_sampler_seed": 7}))


class TestConsistencyFallbackWarning:
    def _comp(self, **kwargs):
        from losses.composite import LossComposite

        entry = {"name": "consistency_cos", "weight": 1.0}
        entry.update(kwargs)
        return LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0}, entry,
        ])

    def test_high_fallback_warns(self):
        out = {"logits": torch.randn(4, 2),
               "feat_v1": torch.randn(4, 8), "feat_v2": torch.randn(4, 8)}
        with pytest.warns(UserWarning, match="falling back to full vector"):
            self._comp()(out, torch.randint(0, 2, (4,)))

    def test_mid_and_staged_fallbacks_warn(self):
        out = {"logits": torch.randn(4, 2),
               "feat_v1": torch.randn(4, 8), "feat_v2": torch.randn(4, 8)}
        labels = torch.randint(0, 2, (4,))
        with pytest.warns(UserWarning, match="falling back to full vector"):
            self._comp(levels="mid")(out, labels)
        with pytest.warns(UserWarning, match="falling back to full vector"):
            self._comp(levels="staged")(out, labels)

    def test_no_warning_when_levels_present_or_full(self):
        out = {
            "logits": torch.randn(4, 2),
            "feat_v1": torch.randn(4, 8), "feat_v2": torch.randn(4, 8),
            "feat_mid_v1": torch.randn(4, 6), "feat_mid_v2": torch.randn(4, 6),
            "feat_high_v1": torch.randn(4, 8), "feat_high_v2": torch.randn(4, 8),
        }
        labels = torch.randint(0, 2, (4,))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._comp()(out, labels)
            self._comp(levels="mid")(out, labels)
            self._comp(levels="staged")(out, labels)
            self._comp(levels="full")(
                {"logits": out["logits"], "feat_v1": out["feat_v1"],
                 "feat_v2": out["feat_v2"]}, labels)


class TestOddBatchScoping:
    @pytest.mark.parametrize("batch", [1, 3, 5, 7])
    def test_single_path_never_drops_samples(self, batch):
        model = _detector()
        model.eval()
        g = torch.Generator().manual_seed(0)
        rgb = torch.randn(batch, 3, 16, 16, generator=g)
        freq = torch.randn(batch, 3, 16, 16, generator=g)
        with torch.no_grad():
            out = model(rgb, freq, doubled=False)
        assert out["logits"].shape == (batch, 2)
        assert out["feat_v1"].shape[0] == batch

    def test_doubled_train_batches_even_by_construction(self):
        trainer = _core_trainer()
        rgb = (torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16))
        freq = (torch.randn(2, 3, 16, 16), torch.randn(2, 3, 16, 16))
        label = torch.tensor([0.0, 1.0])
        _, _, doubled_label = trainer._process_batch((rgb, freq, label))
        assert doubled_label.size(0) % 2 == 0


class TestDedupes:
    def test_concat_compute_matches_pooled(self):
        from models.fusion.concat import ConcatFusion

        fusion = ConcatFusion()
        torch.manual_seed(0)
        streams = [
            (torch.randn(2, 32, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 32, 8, 8), torch.randn(2, 1, 8, 8)),
            (torch.randn(2, 64, 4, 4), torch.randn(2, 1, 4, 4)),
            (torch.randn(2, 64, 4, 4), torch.randn(2, 1, 4, 4)),
        ]
        assert torch.allclose(fusion.compute(streams), fusion._pooled(streams))

    def test_shared_summary_helper(self):
        from trainer.common import format_epoch_summary

        gap = {"gap": 0.5, "p_fake_given_real": 0.2, "p_fake_given_fake": 0.7}
        for tag in ("Epoch", "Val"):
            line = format_epoch_summary(tag, 0, 1.0, 0.8, 0.9, gap, 3.25, 10.0)
            assert line.startswith(f"{tag} 1 done")
            for key in ("loss=1.0000", "acc=0.8000", "auc=0.9000",
                        "feat_norm=3.2500", "gap=0.5000"):
                assert key in line

    def test_shared_stub_backbone_used(self):
        import tests.unit.test_consistency_high_only as m1
        import tests.unit.test_detector_single_batch as m2

        assert m1._StubBackbone is StubBackbone
        assert m2._StubBackbone is StubBackbone


class TestAblationConfigExposure:
    def test_rfam_core_yaml_exposes_ablation_knobs(self):
        import pathlib

        text = pathlib.Path("configs/rfam_core.yaml").read_text()
        for knob in ("rgb_only", "levels", "accum_steps",
                     "freeze_early_bn_blocks", "bottleneck_ratio",
                     "head_lr_mult", "warmup_epochs"):
            assert knob in text, f"missing knob {knob}"

    def test_ship_config_validates_with_new_optimizer_keys(self):
        from config import load_config

        cfg = load_config("configs/rfam_core.yaml")
        assert float(cfg.optimizer.head_lr_mult) == 1.0
        assert int(cfg.optimizer.warmup_epochs) == 0
