import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.mpsm import MPSM
from trainer.common import save_checkpoint
from trainer.rfam_trainer import RFAMTrainer


class _SynthDataset(Dataset):
    def __init__(self, size=16, k=5):
        self.size = size
        self.k = k

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rgb = torch.randn(3, 299, 299)
        freq = torch.randn(3, 299, 299)
        label = float(idx % 2)
        sim_k = self.k * self.k
        gt_sim = torch.rand(sim_k, sim_k)
        path = f"/fake/path/{idx}.png"
        return rgb, freq, label, gt_sim, path


class TestRFAMTrainingIntegration:
    def test_one_epoch_training(self):
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

        train_ds = _SynthDataset(size=16)
        val_ds = _SynthDataset(size=8)
        train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "similarity_mse", "weight": 10.0},
        ])

        trainer = RFAMTrainer(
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

    def test_checkpoint_save_and_resume(self):
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

        state = {
            "model": model.state_dict(),
            "rfam_low": model.rfam_low.state_dict(),
            "rfam_mid": model.rfam_mid.state_dict(),
            "rfam_high": model.rfam_high.state_dict(),
            "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
            "acc": 0.85,
            "auc": 0.92,
            "epoch": 5,
            "training_mode": "rfam",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            assert os.path.exists(ckpt_path)

            loaded = torch.load(ckpt_path, weights_only=False)
            model2 = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)
            model2.load_state_dict(loaded["model"])
            model2.rfam_low.load_state_dict(loaded["rfam_low"])
            model2.rfam_mid.load_state_dict(loaded["rfam_mid"])
            model2.rfam_high.load_state_dict(loaded["rfam_high"])

            assert loaded["acc"] == 0.85
            assert loaded["auc"] == 0.92
            assert loaded["epoch"] == 5
            assert loaded["training_mode"] == "rfam"

            model.eval()
            model2.eval()
            x = torch.randn(4, 3, 299, 299)
            with torch.no_grad():
                out1 = model(x, x)
                out2 = model2(x, x)
            assert torch.allclose(out1["logits"], out2["logits"], atol=1e-6)
