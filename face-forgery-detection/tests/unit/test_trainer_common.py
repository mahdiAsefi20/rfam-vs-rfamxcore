import os
import tempfile

import torch

from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion


class TestAverageMeter:
    def test_update_and_average(self):
        from trainer.common import AverageMeter
        m = AverageMeter()
        m.update(10, 1)
        m.update(20, 1)
        assert m.avg == 15.0
        assert m.sum == 30.0
        assert m.count == 2

    def test_reset(self):
        from trainer.common import AverageMeter
        m = AverageMeter()
        m.update(5, 1)
        m.reset()
        assert m.avg == 0
        assert m.count == 0

    def test_multiple_batches(self):
        from trainer.common import AverageMeter
        m = AverageMeter()
        m.update(10, 2)
        m.update(20, 3)
        assert m.avg == 16.0
        assert m.count == 5


class TestAverageMeterDict:
    def test_update_dict(self):
        from trainer.common import AverageMeterDict
        m = AverageMeterDict()
        m.update({"loss": 1.0, "acc": 0.5}, 2)
        m.update({"loss": 2.0, "acc": 0.7}, 3)
        assert abs(m.avg("loss") - 1.6) < 1e-6
        assert abs(m.avg("acc") - 0.62) < 1e-6

    def test_reset(self):
        from trainer.common import AverageMeterDict
        m = AverageMeterDict()
        m.update({"loss": 1.0}, 1)
        m.reset()
        assert m.avg("loss") == 0.0


class TestEarlyStopping:
    def test_no_improvement_triggers_stop(self):
        from trainer.common import EarlyStopping
        stopper = EarlyStopping(patience=3)
        for _ in range(3):
            stopper(0.5)
            assert not stopper.should_stop
        stopper(0.5)
        assert stopper.should_stop

    def test_improvement_resets_counter(self):
        from trainer.common import EarlyStopping
        stopper = EarlyStopping(patience=3)
        stopper(0.3)
        assert not stopper.should_stop
        stopper(0.25)
        assert not stopper.should_stop
        stopper(0.2)
        assert not stopper.should_stop
        stopper(0.35)
        assert stopper.best == 0.35
        assert stopper.counter == 0
        assert not stopper.should_stop

    def test_best_value_tracked(self):
        from trainer.common import EarlyStopping
        stopper = EarlyStopping(patience=2, mode="max")
        stopper(0.5)
        assert stopper.best == 0.5
        stopper(0.6)
        assert stopper.best == 0.6
        stopper(0.55)
        assert stopper.best == 0.6

    def test_min_mode(self):
        from trainer.common import EarlyStopping
        stopper = EarlyStopping(patience=2, mode="min")
        stopper(0.5)
        assert stopper.best == 0.5
        stopper(0.3)
        assert stopper.best == 0.3
        stopper(0.4)
        assert stopper.best == 0.3


class TestCheckpoint:
    def test_save_and_load(self):
        from trainer.common import load_checkpoint, save_checkpoint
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
            path = os.path.join(tmpdir, "ckpt.pth")
            save_checkpoint(state, path)
            assert os.path.exists(path)
            loaded = load_checkpoint(path)
            assert loaded["acc"] == 0.85
            assert loaded["auc"] == 0.92
            assert loaded["epoch"] == 5
            assert loaded["training_mode"] == "rfam_core"

    def test_checkpoint_keys(self):
        from trainer.common import load_checkpoint, save_checkpoint
        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        state = {
            "model": model.state_dict(),
            "rfam_low": model.rfam_low.state_dict(),
            "rfam_mid": model.rfam_mid.state_dict(),
            "rfam_high": model.rfam_high.state_dict(),
            "optimizer": torch.optim.Adam(model.parameters()).state_dict(),
            "acc": 0.0,
            "auc": 0.0,
            "epoch": -1,
            "training_mode": "rfam_core",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "ckpt.pth")
            save_checkpoint(state, path)
            loaded = load_checkpoint(path)
            expected_keys = ["model", "rfam_low", "rfam_mid", "rfam_high",
                             "optimizer", "acc", "auc", "epoch", "training_mode"]
            for key in expected_keys:
                assert key in loaded
