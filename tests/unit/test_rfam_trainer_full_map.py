import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.mpsm import MPSM
from trainer.rfam_trainer import RFAMTrainer


class _FixedDataset(Dataset):
    def __init__(self, size=8, k=5):
        self.size = size
        self.k = k
        self.rgb = torch.randn(3, 299, 299)
        self.freq = torch.randn(3, 299, 299)
        self.gt_sim = torch.full((k * k, k * k), 0.5)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.rgb, self.freq, float(idx % 2), self.gt_sim, f"/fake/{idx}.png"


class _RecordingComposite(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.sim_history = []
        self.pred_shapes = []

    def forward(self, model_out, labels):
        total, loss_dict = self.inner(model_out, labels)
        self.sim_history.append(loss_dict["similarity_mse"].item())
        self.pred_shapes.append(model_out["pred_sim"].shape)
        return total, loss_dict


class _HookModel(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.grad_norms = []

    def forward(self, rgb, freq):
        out = self.inner(rgb, freq)
        out["pred_sim"].register_hook(self._grad_hook)
        return out

    def _grad_hook(self, grad):
        self.grad_norms.append(grad.abs().sum().item())
        return grad


def _make_trainer(model=None, dataset=None, size=8, batch_size=4, record=False):
    if model is None:
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        model = Detector(backbone=backbone, fusion=MPSM(k=5), mode="rfam", num_classes=2)
    if dataset is None:
        dataset = _FixedDataset(size=size)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_composite = LossComposite([
        {"name": "ce", "weight": 1.0, "real_weight": 4.0},
        {"name": "similarity_mse", "weight": 10.0},
    ])
    if record:
        loss_composite = _RecordingComposite(loss_composite)

    trainer = RFAMTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        loss_composite=loss_composite,
        config={"training": {"amp": False}},
    )
    return trainer, loss_composite


class TestRFAMTrainerFullMap:
    def test_reshape_gt_sim_removed(self):
        trainer, _ = _make_trainer()
        assert not hasattr(trainer, "_reshape_gt_sim")

    def test_full_map_shapes_flow_into_similarity_mse(self):
        trainer, recorder = _make_trainer(size=8, batch_size=4, record=True)
        trainer.train_epoch(epoch=0)
        assert len(recorder.pred_shapes) > 0
        for shape in recorder.pred_shapes:
            assert shape == (4, 25, 25)
        assert all(v is not None for v in recorder.sim_history)

    def test_similarity_mse_decreases_over_epoch(self):
        trainer, recorder = _make_trainer(size=16, batch_size=4, record=True)
        trainer.train_epoch(epoch=0)
        first_half = recorder.sim_history[: len(recorder.sim_history) // 2]
        second_half = recorder.sim_history[len(recorder.sim_history) // 2:]
        assert len(first_half) > 0 and len(second_half) > 0
        assert sum(second_half) / len(second_half) < sum(first_half) / len(first_half)

    def test_gradients_reach_mpsm_similarity_map(self):
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        model = Detector(backbone=backbone, fusion=MPSM(k=5), mode="rfam", num_classes=2)
        hooked = _HookModel(model)
        trainer, _ = _make_trainer(model=hooked, size=8, batch_size=4)
        trainer.train_epoch(epoch=0)
        assert len(hooked.grad_norms) > 0
        assert all(n > 0 for n in hooked.grad_norms)
