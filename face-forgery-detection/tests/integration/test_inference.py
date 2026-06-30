import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from inference import Inferencer
from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion
from models.fusion.mpsm import MPSM
from trainer.common import save_checkpoint
from trainer.rfam_core_trainer import RFAMxCORETrainer
from trainer.rfam_trainer import RFAMTrainer


class _RFAMSynthDataset(Dataset):
    def __init__(self, size=8, k=5):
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
        return rgb, freq, label, gt_sim, f"/path/{idx}.png"


class _CoreSynthDataset(Dataset):
    def __init__(self, size=8):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rgb = torch.randn(3, 299, 299)
        freq = torch.randn(3, 299, 299)
        label = float(idx % 2)
        return rgb, freq, label


class TestInferenceFromRFAMTraining:
    def test_rfam_inference_after_training(self):
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

        train_ds = _RFAMSynthDataset(size=8)
        loader = DataLoader(train_ds, batch_size=4, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "similarity_mse", "weight": 10.0},
        ])

        trainer = RFAMTrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
        )
        trainer.train_epoch(epoch=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "rfam_best.pth")
            state = {
                "model": model.state_dict(),
                "rfam_low": model.rfam_low.state_dict(),
                "rfam_mid": model.rfam_mid.state_dict(),
                "rfam_high": model.rfam_high.state_dict(),
                "optimizer": optimizer.state_dict(),
                "acc": 0.5,
                "auc": 0.5,
                "epoch": 0,
                "training_mode": "rfam",
                "config": {
                    "training_mode": "rfam",
                    "backbone": {"name": "xception", "fc_in_features": 625},
                    "fusion": {"name": "mpsm", "patch_size": 5},
                },
            }
            save_checkpoint(state, ckpt_path)

            inferencer = Inferencer(ckpt_path, device="cpu")
            assert inferencer.training_mode == "rfam"

            test_ds = _RFAMSynthDataset(size=4)
            test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)
            metrics, predictions = inferencer.run(test_loader)

            assert "accuracy" in metrics
            assert "auc" in metrics
            assert "tdr" in metrics
            assert isinstance(predictions, list)
            assert len(predictions) == 4
            for path, score, label in predictions:
                assert isinstance(path, str)
                assert isinstance(score, float)
                assert isinstance(label, int)


class TestInferenceFromRFAMxCORETraining:
    def test_rfam_core_inference_after_training(self):
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        train_ds = _CoreSynthDataset(size=8)
        loader = DataLoader(train_ds, batch_size=4, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": 0.1},
        ])

        trainer = RFAMxCORETrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
        )
        trainer.train_epoch(epoch=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "rfam_core_best.pth")
            state = {
                "model": model.state_dict(),
                "rfam_low": model.rfam_low.state_dict(),
                "rfam_mid": model.rfam_mid.state_dict(),
                "rfam_high": model.rfam_high.state_dict(),
                "optimizer": optimizer.state_dict(),
                "acc": 0.5,
                "auc": 0.5,
                "epoch": 0,
                "training_mode": "rfam_core",
                "config": {
                    "training_mode": "rfam_core",
                    "backbone": {"name": "xception", "fc_in_features": 3504},
                    "fusion": {"name": "concat"},
                },
            }
            save_checkpoint(state, ckpt_path)

            inferencer = Inferencer(ckpt_path, device="cpu")
            assert inferencer.training_mode == "rfam_core"

            test_ds = _CoreSynthDataset(size=4)
            test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)
            metrics, predictions = inferencer.run(test_loader)

            assert "accuracy" in metrics
            assert "auc" in metrics
            assert "tdr" in metrics
            assert isinstance(predictions, list)
            assert len(predictions) == 4
