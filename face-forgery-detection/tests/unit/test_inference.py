import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion
from models.fusion.mpsm import MPSM
from trainer.common import save_checkpoint


class _SynthDataset(Dataset):
    def __init__(self, size=8, mode="rfam_core"):
        self.size = size
        self.mode = mode

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rgb = torch.randn(3, 299, 299)
        freq = torch.randn(3, 299, 299)
        label = float(idx % 2)
        if self.mode == "rfam":
            gt_sim = torch.rand(25, 25)
            return rgb, freq, label, gt_sim, f"/path/{idx}.png"
        return rgb, freq, label


class TestInferencerLoadsCheckpoint:
    def test_rfam_core_mode(self):
        from inference import Inferencer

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
            "config": {
                "training_mode": "rfam_core",
                "backbone": {"name": "xception", "fc_in_features": 3504},
                "fusion": {"name": "concat"},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")
            assert inferencer.training_mode == "rfam_core"
            assert hasattr(inferencer.model, "backbone")
            assert hasattr(inferencer.model, "rfam_low")

    def test_rfam_mode(self):
        from inference import Inferencer

        backbone = XceptionBackbone(fc_in_features=25, num_classes=2, pretrained=False)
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
            "config": {
                "training_mode": "rfam",
                "backbone": {"name": "xception", "fc_in_features": 25},
                "fusion": {"name": "mpsm", "patch_size": 5},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")
            assert inferencer.training_mode == "rfam"
            assert inferencer.model.fusion.k == 5


class TestInferencerForward:
    def test_rfam_core_forward_shape(self):
        from inference import Inferencer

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
            "config": {
                "training_mode": "rfam_core",
                "backbone": {"name": "xception", "fc_in_features": 3504},
                "fusion": {"name": "concat"},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")

            batch = (
                torch.randn(4, 3, 299, 299),
                torch.randn(4, 3, 299, 299),
                torch.randint(0, 2, (4,)).float(),
            )
            result = inferencer._forward_batch(batch)
            assert "logits" in result
            assert result["logits"].shape == (4, 2)

    def test_rfam_forward_shape(self):
        from inference import Inferencer

        backbone = XceptionBackbone(fc_in_features=25, num_classes=2, pretrained=False)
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
            "config": {
                "training_mode": "rfam",
                "backbone": {"name": "xception", "fc_in_features": 25},
                "fusion": {"name": "mpsm", "patch_size": 5},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")

            batch = (
                torch.randn(4, 3, 299, 299),
                torch.randn(4, 3, 299, 299),
                torch.randint(0, 2, (4,)).float(),
                torch.rand(4, 25, 25),
                ["/path/img.png"] * 4,
            )
            result = inferencer._forward_batch(batch)
            assert "logits" in result
            assert result["logits"].shape == (4, 2)


class TestInferencerRun:
    def test_rfam_core_run_returns_metrics(self):
        from inference import Inferencer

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
            "config": {
                "training_mode": "rfam_core",
                "backbone": {"name": "xception", "fc_in_features": 3504},
                "fusion": {"name": "concat"},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")

            dataset = _SynthDataset(size=8, mode="rfam_core")
            loader = DataLoader(dataset, batch_size=4)
            metrics, predictions = inferencer.run(loader)
            assert isinstance(metrics, dict)
            assert "accuracy" in metrics
            assert "auc" in metrics
            assert "tdr" in metrics
            assert isinstance(predictions, list)
            assert len(predictions) == 8

    def test_rfam_run_returns_metrics(self):
        from inference import Inferencer

        backbone = XceptionBackbone(fc_in_features=25, num_classes=2, pretrained=False)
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
            "config": {
                "training_mode": "rfam",
                "backbone": {"name": "xception", "fc_in_features": 25},
                "fusion": {"name": "mpsm", "patch_size": 5},
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "best.pth")
            save_checkpoint(state, ckpt_path)
            inferencer = Inferencer(ckpt_path, device="cpu")

            dataset = _SynthDataset(size=8, mode="rfam")
            loader = DataLoader(dataset, batch_size=4)
            metrics, predictions = inferencer.run(loader)
            assert isinstance(metrics, dict)
            assert "accuracy" in metrics
            assert "auc" in metrics
            assert "tdr" in metrics
            assert isinstance(predictions, list)
            assert len(predictions) == 8
            for path, score, label in predictions:
                assert isinstance(path, str)
                assert isinstance(score, float)
                assert isinstance(label, int)
