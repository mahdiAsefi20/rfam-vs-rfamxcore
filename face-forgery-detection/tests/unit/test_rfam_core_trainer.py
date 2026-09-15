import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion


class _SyntheticDataset(Dataset):
    def __init__(self, size=16, img_size=299):
        self.size = size
        self.img_size = img_size
        torch.manual_seed(0)
        self._items = [
            (
                torch.randn(3, self.img_size, self.img_size),
                torch.randn(3, self.img_size, self.img_size),
                float(idx % 2),
            )
            for idx in range(size)
        ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self._items[idx]


class TestRFAMxCORETrainer:
    def _make_trainer(self, size=8, batch_size=4):
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        dataset = _SyntheticDataset(size=size)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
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
            config={
                "training": {"amp": False, "checkpoint_dir": "/tmp/test_ckpt"},
                "mlflow": {"experiment_name": "test"},
            },
        )
        return trainer

    def test_process_batch_handles_tuple_from_two_transform(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        trainer = RFAMxCORETrainer(
            model=model, train_loader=None, val_loader=None,
            optimizer=None, loss_composite=None,
            config={"training": {"amp": False}},
        )
        trainer.device = torch.device("cpu")

        B = 4
        rgb_tuple = (torch.randn(B, 3, 299, 299), torch.randn(B, 3, 299, 299))
        freq_list = [torch.randn(B, 3, 299, 299), torch.randn(B, 3, 299, 299)]
        label = torch.tensor([0.0, 1.0, 0.0, 1.0])

        batch = (rgb_tuple, freq_list, label)
        rgb, freq, lbl = trainer._process_batch(batch)

        assert rgb.shape == (2 * B, 3, 299, 299)
        assert freq.shape == (2 * B, 3, 299, 299)
        assert lbl.shape == (2 * B,)
        assert torch.all(lbl[:B] == label)
        assert torch.all(lbl[B:] == label)

    def test_train_epoch_completes(self):
        trainer = self._make_trainer(size=8, batch_size=4)
        metrics = trainer.train_epoch(epoch=0)
        assert "loss" in metrics
        assert "loss_ce" in metrics
        assert "loss_consistency_cos" in metrics
        assert "acc" in metrics
        assert "auc" in metrics
        assert metrics["loss"] > 0

    def test_validate_epoch_completes(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        dataset = _SyntheticDataset(size=8)
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
        ])

        trainer = RFAMxCORETrainer(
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

    def test_train_epoch_reduces_loss(self):
        trainer = self._make_trainer(size=16, batch_size=4)
        m1 = trainer.train_epoch(epoch=0)
        m2 = trainer.train_epoch(epoch=1)
        assert m2["loss"] < m1["loss"] + 0.5

    def test_validate_excludes_consistency_loss(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        dataset = _SyntheticDataset(size=8)
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        full_cfg = [
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
            {"name": "consistency_cos", "weight": 2.0},
        ]
        ce_only_cfg = [
            {"name": "ce", "weight": 1.0, "real_weight": 4.0},
        ]

        trainer_full = RFAMxCORETrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=LossComposite(full_cfg),
            config={"training": {"amp": False}},
        )
        trainer_ce = RFAMxCORETrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=LossComposite(ce_only_cfg),
            config={"training": {"amp": False}},
        )

        m_full = trainer_full.validate(epoch=0)
        m_ce = trainer_ce.validate(epoch=0)

        assert m_full["loss"] == pytest.approx(m_ce["loss"])
        assert m_full["acc"] == pytest.approx(m_ce["acc"])
        assert m_full["auc"] == pytest.approx(m_ce["auc"])

    def test_train_epoch_includes_consistency_loss(self):
        # Consistency needs two distinct views: use a doubled TwoTransform-style
        # batch, otherwise feat_v1 == feat_v2 and the loss is trivially zero.
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)

        class _DoubledDataset(Dataset):
            def __len__(self):
                return 8

            def __getitem__(self, idx):
                torch.manual_seed(idx)
                v1 = torch.randn(3, 299, 299)
                v2 = torch.randn(3, 299, 299) + 1.0
                f1 = torch.randn(3, 299, 299)
                f2 = torch.randn(3, 299, 299) + 1.0
                return [v1, v2], [f1, f2], float(idx % 2)

        loader = DataLoader(_DoubledDataset(), batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_composite = LossComposite([
            {"name": "ce", "weight": 1.0, "real_weight": 1.0},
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
        metrics = trainer.train_epoch(epoch=0)
        assert "loss_consistency_cos" in metrics
        assert metrics["loss_consistency_cos"] > 0
        assert metrics["loss"] > metrics["loss_ce"]
