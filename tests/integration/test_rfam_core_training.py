import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion
from trainer.common import save_checkpoint
from trainer.rfam_core_trainer import RFAMxCORETrainer


class _SynthDataset(Dataset):
    def __init__(self, size=16):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rgb = torch.randn(3, 299, 299)
        freq = torch.randn(3, 299, 299)
        label = float(idx % 2)
        return rgb, freq, label


class _PairSynthDataset(Dataset):
    """Two decorrelated views of the same synthetic image.

    Mirrors the rfam_core data flow: ``TwoTransform`` produces two augmented
    views of one face and the trainer concatenates them, so the forward pass
    pairs batch half 1 (view 1s) with batch half 2 (view 2s). Here view 2 is
    view 1 plus gaussian noise (sigma=1.0), which decorrelates the initial
    fused features just like the DFDC_selim pipeline's JPEG/noise/blur stages
    do on real data (measured view cosine ~0.8 vs ~0.99 for near-identical
    views). The frequency stream inherits the same pairing.
    """

    def __init__(self, size=32, sigma=1.0):
        self.size = size
        self.sigma = sigma

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        torch.manual_seed(1000 + idx)
        rgb1 = torch.randn(3, 299, 299)
        rgb2 = rgb1 + self.sigma * torch.randn(3, 299, 299)
        freq1 = torch.randn(3, 299, 299)
        freq2 = freq1 + self.sigma * torch.randn(3, 299, 299)
        label = float(idx % 2)
        return [rgb1, rgb2], [freq1, freq2], label


class TestRFAMxCORETrainingIntegration:
    def test_one_epoch_training(self):
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        train_ds = _SynthDataset(size=16)
        val_ds = _SynthDataset(size=8)
        train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": 0.1},
        ])

        trainer = RFAMxCORETrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
        )

        train_metrics, val_metrics = trainer.train(start_epoch=0, num_epochs=1)

        assert isinstance(train_metrics, dict)
        assert isinstance(val_metrics, dict)
        assert "loss" in train_metrics
        assert "acc" in train_metrics
        assert "auc" in train_metrics
        assert train_metrics["loss"] > 0

    def test_consistency_signal_alive_over_epoch(self):
        """The CORE consistency term must be alive, not dead on arrival.

        Paper-critical behavior (PRD 13 / issue 19): with the squared
        ``mean((1 - cos)^2)`` loss (CORE Eq. 1-2) and decorrelated view
        pairs, the raw consistency loss must (1) start meaningfully above
        the ~0.003 collapse seen with near-identical views, (2) decrease
        from the early batches to the late batches of the epoch as training
        pulls the two views' features together, and (3) contribute a
        non-negligible share (here weight 2.0, the shipped ``rfam_core``
        config alpha) of the total loss at epoch start.

        Issue #6 recalibration: the default consistency scope is now the
        high-level semantic slice only (low/mid no longer contribute), which
        starts smaller (~0.02 vs ~0.13 full-vector at init) because high
        features are already more view-invariant -- that is the point of the
        restriction. Thresholds below reflect the high-only calibration while
        keeping the original intent (alive, decreasing, non-negligible).
        """
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        train_ds = _PairSynthDataset(size=32, sigma=1.0)
        val_ds = _PairSynthDataset(size=8, sigma=1.0)
        train_loader = DataLoader(train_ds, batch_size=4, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        consistency_weight = 2.0
        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": consistency_weight},
        ])

        trainer = RFAMxCORETrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
            record_batch_history=True,
        )

        trainer.train(start_epoch=0, num_epochs=1)

        history = trainer.batch_history
        assert len(history) == 8
        cons = [b["loss_consistency_cos"] for b in history]

        first = cons[0]
        # High-only calibration (issue #6): ~0.02 at init, still clearly above
        # the ~0.003 collapse floor (was > 0.05 for the legacy full vector).
        # Threshold keeps ~2x margin under GPU nondeterminism.
        assert first > 0.008, f"early consistency {first:.4f} collapsed toward the ~0.003 floor"

        assert cons[-1] < first, (
            f"consistency must decrease over the epoch: last batch {cons[-1]:.4f} "
            f"vs first batch {first:.4f}"
        )
        quarter = len(cons) // 4
        early_mean = sum(cons[:quarter]) / quarter
        late_mean = sum(cons[-quarter:]) / quarter
        assert late_mean < early_mean / 2, (
            f"consistency must trend down: early-mean {early_mean:.4f} vs late-mean {late_mean:.4f}"
        )

        share = consistency_weight * first / history[0]["loss"]
        # High-only calibration (issue #6): ~0.04 share at init (was > 0.10
        # for the legacy full vector, which included sensitive low/mid terms).
        # Threshold keeps ~2x margin under GPU nondeterminism.
        assert share > 0.02, (
            f"consistency share of total at epoch start {share:.3f} is negligible"
        )

    def test_checkpoint_save_and_resume(self):
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        state = {
            "model": model.state_dict(),
            "rfam_low": model.rfam_low.state_dict(),
            "rfam_mid": model.rfam_mid.state_dict(),
            "rfam_high": model.rfam_high.state_dict(),
            "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
            "acc": 0.85,
            "auc": 0.92,
            "epoch": 5,
            "training_mode": "rfam_core",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            assert os.path.exists(ckpt_path)

            loaded = torch.load(ckpt_path, weights_only=False)
            model2 = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
            model2.load_state_dict(loaded["model"])
            model2.rfam_low.load_state_dict(loaded["rfam_low"])
            model2.rfam_mid.load_state_dict(loaded["rfam_mid"])
            model2.rfam_high.load_state_dict(loaded["rfam_high"])

            assert loaded["acc"] == 0.85
            assert loaded["auc"] == 0.92
            assert loaded["epoch"] == 5
            assert loaded["training_mode"] == "rfam_core"

            model.eval()
            model2.eval()
            x = torch.randn(4, 3, 299, 299)
            with torch.no_grad():
                out1 = model(x, x)
                out2 = model2(x, x)
            assert torch.allclose(out1["logits"], out2["logits"], atol=1e-6)
