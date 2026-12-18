import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from evaluation.metrics import compute_fake_prob_gap

# NOTE: `src.train` (not plain `train`) — the deprecated root train.py shadows
# the module name under pytest's sys.path layout.
from src.train import (
    _build_val_loader,
    detection_metrics,
    evaluate_per_manipulation,
    score_loader,
    update_best,
)
from trainer.common import StratifiedBatchSampler


class TestUpdateBest:
    def test_majority_classifier_is_not_best(self):
        # Fake-majority val: 80% accuracy at chance AUC must not dethrone a
        # lower-accuracy, higher-AUC incumbent.
        is_best, best_acc, best_auc = update_best({"acc": 0.80, "auc": 0.50}, 0.70, 0.75)
        assert is_best is False
        assert best_auc == 0.75
        # Accuracy is still tracked as a secondary metric.
        assert best_acc == 0.80

    def test_auc_improvement_with_lower_acc_is_best(self):
        is_best, best_acc, best_auc = update_best({"acc": 0.65, "auc": 0.80}, 0.70, 0.75)
        assert is_best is True
        assert best_auc == 0.80
        assert best_acc == 0.70

    def test_auc_tie_is_not_best(self):
        is_best, _, best_auc = update_best({"acc": 0.90, "auc": 0.75}, 0.70, 0.75)
        assert is_best is False
        assert best_auc == 0.75

    def test_first_epoch_with_signal_is_best(self):
        is_best, best_acc, best_auc = update_best({"acc": 0.55, "auc": 0.60}, 0.0, 0.0)
        assert is_best is True
        assert (best_acc, best_auc) == (0.55, 0.60)


class TestFakeProbGap:
    def test_separated_classes(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        gap = compute_fake_prob_gap(scores, labels)
        assert gap["p_fake_given_real"] == np.mean([0.1, 0.2])
        assert gap["p_fake_given_fake"] == np.mean([0.8, 0.9])
        assert gap["gap"] == gap["p_fake_given_fake"] - gap["p_fake_given_real"]
        assert gap["gap"] > 0.5

    def test_all_fake_collapse_has_zero_gap(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        scores = np.full(8, 0.95)
        gap = compute_fake_prob_gap(scores, labels)
        assert gap["gap"] == pytest.approx(0.0, abs=1e-12)

    def test_all_real_collapse_has_zero_gap(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.full(4, 0.05)
        assert compute_fake_prob_gap(scores, labels)["gap"] == pytest.approx(0.0, abs=1e-12)

    def test_single_class_does_not_crash(self):
        gap = compute_fake_prob_gap(np.array([0.7, 0.8]), np.array([1, 1]))
        assert gap["p_fake_given_real"] == 0.0
        assert gap["p_fake_given_fake"] > 0.0


class TestStratifiedSeededSampler:
    def _labels(self):
        # Fake-majority, fakes-first like the FF++ val split.
        return [1] * 12 + [0] * 4

    def test_fixed_seed_repeats_identical_order(self):
        first = list(StratifiedBatchSampler(self._labels(), batch_size=4, seed=42))
        second = list(StratifiedBatchSampler(self._labels(), batch_size=4, seed=42))
        assert first == second

    def test_full_batches_are_balanced(self):
        sampler = StratifiedBatchSampler(self._labels(), batch_size=4, drop_last=False, seed=42)
        batches = list(sampler)
        # Minority-limited stratified head: 4 reals -> 2 full 2/2 batches.
        for batch in batches[:2]:
            labels = [self._labels()[i] for i in batch]
            assert labels.count(0) == labels.count(1) == 2

    def test_leading_batch_is_never_fake_only(self):
        sampler = StratifiedBatchSampler(self._labels(), batch_size=4, drop_last=False, seed=42)
        batches = list(sampler)
        head = [self._labels()[i] for i in batches[0]]
        assert 0 in head and 1 in head

    def test_drop_last_false_covers_every_sample(self):
        seen = []
        for batch in StratifiedBatchSampler(self._labels(), batch_size=4, drop_last=False, seed=42):
            seen.extend(batch)
        assert sorted(seen) == list(range(16))

    def test_different_seeds_differ(self):
        spin_a = list(StratifiedBatchSampler(self._labels(), batch_size=4, seed=42))
        spin_b = list(StratifiedBatchSampler(self._labels(), batch_size=4, seed=7))
        assert spin_a != spin_b

    def test_unseeded_sampler_still_stratifies(self):
        batches = list(StratifiedBatchSampler(self._labels(), batch_size=4))
        assert len(batches) == 2  # minority-limited, drop_last=True
        for batch in batches:
            labels = [self._labels()[i] for i in batch]
            assert labels.count(0) == labels.count(1) == 2


class _ToyValDataset(Dataset):
    def __init__(self, labels):
        self.labels = list(labels)
        self.imgs = [[f"img_{i}.png", lab] for i, lab in enumerate(self.labels)]
        self.xs = torch.arange(len(self.labels), dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.xs[idx], torch.tensor(self.labels[idx])


def _val_cfg(**training_overrides):
    training = {"batch_size": 4, "num_workers": 0}
    training.update(training_overrides)
    return OmegaConf.create({"training": training})


def _loader_order(loader):
    return [x.item() for batch in loader for x in batch[0]]


class TestBuildValLoader:
    def test_deterministic_across_builds(self):
        labels = [1] * 12 + [0] * 4
        loader_a = _build_val_loader(_ToyValDataset(labels), _val_cfg())
        loader_b = _build_val_loader(_ToyValDataset(labels), _val_cfg())
        assert _loader_order(loader_a) == _loader_order(loader_b)

    def test_stratified_and_full_coverage(self):
        labels = [1] * 12 + [0] * 4
        loader = _build_val_loader(_ToyValDataset(labels), _val_cfg())
        assert sorted(_loader_order(loader)) == list(range(16))
        head = [loader.dataset.labels[i] for i in next(iter(loader.batch_sampler))]
        assert 0 in head and 1 in head

    def test_seed_override_respected(self):
        labels = [1] * 12 + [0] * 4
        loader = _build_val_loader(_ToyValDataset(labels), _val_cfg(val_sampler_seed=7))
        assert loader.batch_sampler.seed == 7
        default_order = _loader_order(_build_val_loader(_ToyValDataset(labels), _val_cfg()))
        assert _loader_order(loader) != default_order


class _StubDetector(torch.nn.Module):
    """Label-encoded pixels in, calibrated logits out (no heavy backbone)."""

    def __init__(self, mode="rfam_core", scale=2.0):
        super().__init__()
        self.mode = mode
        self.scale = scale
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, rgb, freq, doubled=False):
        m = rgb[:, 0, 0, 0] * self.scale
        logits = torch.stack([-m, m], dim=1) + self.dummy
        return {"logits": logits}


class _StubValDataset(Dataset):
    def __init__(self, labels):
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        lab = self.labels[idx]
        rgb = torch.full((3, 8, 8), 1.0 if lab == 1 else -1.0)
        return rgb, torch.zeros(3, 8, 8), float(lab)


class TestScoreAndPerManipulation:
    def test_detection_metrics_separated(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.02, 0.05, 0.95, 0.98])
        metrics = detection_metrics(labels, scores)
        assert metrics["acc"] == 1.0
        assert metrics["auc"] == 1.0
        assert metrics["gap"] > 0.9
        assert metrics["p_fake_given_real"] < 0.1
        assert metrics["p_fake_given_fake"] > 0.9
        assert any(k.startswith("tdr_") for k in metrics)

    def test_detection_metrics_collapse(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        scores = np.full(8, 0.95)  # all-fake: 62.5% acc, chance AUC, zero gap
        metrics = detection_metrics(labels, scores)
        assert metrics["acc"] == 0.625
        assert metrics["auc"] == 0.5
        assert metrics["gap"] == pytest.approx(0.0, abs=1e-12)

    def test_score_loader_and_per_manipulation(self):
        device = torch.device("cuda")
        model = _StubDetector().to(device)
        loaders = {
            "DF": DataLoader(_StubValDataset([0, 0, 1, 1]), batch_size=2),
            "NT": DataLoader(_StubValDataset([0, 1, 0, 1]), batch_size=2),
        }
        results = evaluate_per_manipulation(model, loaders, device, "rfam_core")
        assert set(results.keys()) == {"DF", "NT"}
        for metrics in results.values():
            assert metrics["auc"] == 1.0
            assert metrics["gap"] > 0.9

    def test_score_loader_rfam_mode(self):
        device = torch.device("cuda")
        model = _StubDetector(mode="rfam").to(device)
        loader = DataLoader(_StubValDataset([0, 1]), batch_size=2)
        labels, scores = score_loader(model, loader, device, "rfam")
        assert labels.tolist() == [0.0, 1.0]
        assert scores[0] < 0.1
        assert scores[1] > 0.9


def _assert_gap_keys(metrics):
    for key in ("p_fake_given_real", "p_fake_given_fake", "gap"):
        assert key in metrics, f"missing {key}"
        assert -1.0 <= metrics[key] <= 1.0
    assert metrics["gap"] == (metrics["p_fake_given_fake"] - metrics["p_fake_given_real"])
    assert any(k.startswith("tdr_") for k in metrics)


class _CoreSyntheticDataset(Dataset):
    def __init__(self, size=8):
        self.size = size
        torch.manual_seed(0)
        self._items = [
            (
                torch.randn(3, 299, 299),
                torch.randn(3, 299, 299),
                float(idx % 2),
            )
            for idx in range(size)
        ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self._items[idx]


class _RFAMSyntheticDataset(Dataset):
    def __init__(self, size=8, k=5):
        self.size = size
        self.k = k

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        sim_k = self.k * self.k
        return (
            torch.randn(3, 299, 299),
            torch.randn(3, 299, 299),
            float(idx % 2),
            torch.rand(sim_k, sim_k),
            f"/fake/path/{idx}.png",
        )


class TestTrainerGapLogging:
    def test_core_trainer_logs_gap(self):
        from losses.composite import LossComposite
        from models.backbones.xception import XceptionBackbone
        from models.detector import Detector
        from models.fusion.concat import ConcatFusion
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        fusion = ConcatFusion()
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam_core", num_classes=2)
        loader = DataLoader(_CoreSyntheticDataset(size=8), batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_composite = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        trainer = RFAMxCORETrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
        )
        _assert_gap_keys(trainer.train_epoch(epoch=0))
        _assert_gap_keys(trainer.validate(epoch=0))

    def test_rfam_trainer_logs_gap(self):
        from losses.composite import LossComposite
        from models.backbones.xception import XceptionBackbone
        from models.detector import Detector
        from models.fusion.mpsm import MPSM
        from trainer.rfam_trainer import RFAMTrainer

        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        fusion = MPSM(k=5)
        model = Detector(backbone=backbone, fusion=fusion, mode="rfam", num_classes=2)
        loader = DataLoader(_RFAMSyntheticDataset(size=8), batch_size=4, shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_composite = LossComposite([{"name": "ce", "weight": 1.0, "real_weight": 1.0}])
        trainer = RFAMTrainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            loss_composite=loss_composite,
            config={"training": {"amp": False}},
        )
        _assert_gap_keys(trainer.train_epoch(epoch=0))
        _assert_gap_keys(trainer.validate(epoch=0))
