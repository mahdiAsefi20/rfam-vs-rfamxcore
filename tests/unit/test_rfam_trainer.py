import torch
from torch.utils.data import DataLoader, Dataset

from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.mpsm import MPSM


class _RFAMSyntheticDataset(Dataset):
    def __init__(self, size=16, img_size=299, k=5):
        self.size = size
        self.img_size = img_size
        self.k = k

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rgb = torch.randn(3, self.img_size, self.img_size)
        freq = torch.randn(3, self.img_size, self.img_size)
        label = float(idx % 2)
        sim_k = self.k * self.k
        gt_sim = torch.rand(sim_k, sim_k)
        path = f"/fake/path/{idx}.png"
        return rgb, freq, label, gt_sim, path


class TestRFAMTrainer:
    def _make_trainer(self, size=8, batch_size=4):
        from trainer.rfam_trainer import RFAMTrainer

        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

        dataset = _RFAMSyntheticDataset(size=size)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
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
            config={
                "training": {"amp": False, "checkpoint_dir": "/tmp/test_ckpt"},
                "mlflow": {"experiment_name": "test"},
            },
        )
        return trainer

    def test_train_epoch_completes(self):
        trainer = self._make_trainer(size=8, batch_size=4)
        metrics = trainer.train_epoch(epoch=0)
        assert "loss" in metrics
        assert "loss_ce" in metrics
        assert "loss_similarity_mse" in metrics
        assert "acc" in metrics
        assert "auc" in metrics
        assert metrics["loss"] > 0

    def test_validate_epoch_completes(self):
        from trainer.rfam_trainer import RFAMTrainer

        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)

        dataset = _RFAMSyntheticDataset(size=8)
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
        ])

        trainer = RFAMTrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={
                "training": {"amp": False, "checkpoint_dir": "/tmp/test_ckpt"},
                "mlflow": {"experiment_name": "test"},
            },
        )

        metrics = trainer.validate(epoch=0)
        assert "loss" in metrics
        assert "acc" in metrics
        assert "auc" in metrics
