import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets.base_dataset import BaseDataset
from losses.composite import LossComposite
from models.backbones.xception import XceptionBackbone
from models.detector import Detector
from models.fusion.concat import ConcatFusion
from models.fusion.mpsm import MPSM
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform


class _RecordingTransform:
    """Deterministic CHW [0, 1] transform that records its input shapes."""

    def __init__(self):
        self.shapes = []

    def __call__(self, x):
        arr = np.asarray(x)
        self.shapes.append(arr.shape)
        return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


class _DummyFreqCue:
    signed = False

    def __call__(self, x):
        return x


def _make_pair_images(tmpdir, size=32, forged_patch=True):
    rng = np.random.RandomState(0)
    real = rng.randint(0, 255, (size, size, 3), dtype=np.uint8)
    fake = real.copy()
    if forged_patch:
        fake[4:16, 4:16] = 255 - fake[4:16, 4:16]
    image_dir = os.path.join(tmpdir, "original", "v0")
    fake_dir = os.path.join(tmpdir, "Deepfakes", "v0_t0")
    os.makedirs(image_dir)
    os.makedirs(fake_dir)
    real_path = os.path.join(image_dir, "000.png")
    fake_path = os.path.join(fake_dir, "000.png")
    Image.fromarray(real).save(real_path)
    Image.fromarray(fake).save(fake_path)
    return real_path, fake_path, real, fake


class TestMPSMLevelFeatures:
    def test_compute_levels_matches_concat_pooling(self):
        streams = [
            (torch.randn(2, 8, 8, 8), torch.rand(2, 1, 8, 8)),
            (torch.randn(2, 8, 8, 8), torch.rand(2, 1, 8, 8)),
            (torch.randn(2, 12, 4, 4), torch.rand(2, 1, 4, 4)),
            (torch.randn(2, 12, 4, 4), torch.rand(2, 1, 4, 4)),
            (torch.randn(2, 16, 2, 2), torch.rand(2, 1, 2, 2)),
            (torch.randn(2, 16, 2, 2), torch.rand(2, 1, 2, 2)),
        ]
        mpsm_levels = MPSM(k=5).compute_levels(streams)
        concat_levels = ConcatFusion().compute_levels(streams)
        for key in ("low", "mid", "high"):
            assert torch.allclose(mpsm_levels[key], concat_levels[key])


class TestMPSMCoreDetector:
    def _model(self):
        backbone = XceptionBackbone(fc_in_features=625, num_classes=2, pretrained=False)
        model = Detector(
            backbone=backbone, fusion=MPSM(k=5), mode="rfam_core", num_classes=2
        )
        return model

    def test_single_view_forward_exposes_map_and_levels(self):
        model = self._model()
        rgb = torch.randn(2, 3, 299, 299)
        freq = torch.randn(2, 3, 299, 299)
        out = model(rgb, freq, doubled=False)
        assert out["logits"].shape == (2, 2)
        assert out["pred_sim"].shape == (2, 25, 25)
        assert out["feat_v1"].shape == (2, 625)
        assert out["feat_mid_v1"].shape == out["feat_mid_v2"].shape
        assert out["feat_high_v1"].shape == out["feat_high_v2"].shape

    def test_doubled_forward_splits_view_features(self):
        model = self._model()
        rgb = torch.cat([torch.randn(2, 3, 299, 299), torch.randn(2, 3, 299, 299)])
        freq = torch.cat([torch.randn(2, 3, 299, 299), torch.randn(2, 3, 299, 299)])
        out = model(rgb, freq, doubled=True)
        assert out["logits"].shape == (4, 2)
        assert out["pred_sim"].shape == (4, 25, 25)
        assert out["feat_v1"].shape == (2, 625)
        assert out["feat_v2"].shape == (2, 625)


class TestReplayAlignedSimilarityTarget:
    def test_dfdc_replay_reproduces_same_and_resized_pair(self):
        transform = TwoTransform(
            get_augmentation("DFDC_selim", image_size=64, include_normalize=False)
        )
        rng = np.random.RandomState(1)
        a = Image.fromarray(rng.randint(0, 255, (80, 80, 3), dtype=np.uint8))
        b = Image.fromarray(rng.randint(0, 255, (95, 95, 3), dtype=np.uint8))
        views, replays = transform.apply_with_replay(a)
        assert len(views) == 2 and len(replays) == 2
        for view, replay_info in zip(views, replays):
            same_views = transform.replay(a, replay_info)
            assert torch.allclose(same_views[0], view)
            pair_img = b.resize(a.size, Image.BILINEAR)
            pair_views = transform.replay(pair_img, replay_info)
            assert pair_views[0].shape == view.shape
            assert torch.equal(
                pair_views[0],
                transform.replay(pair_img, replay_info)[0],
            )

    def test_real_similarity_target_skips_pair_lookup(self, tmp_path):
        _, fake_path, _, _ = _make_pair_images(str(tmp_path))
        transform = TwoTransform(
            get_augmentation("DFDC_selim", image_size=32, include_normalize=False)
        )
        ds = BaseDataset(
            root=str(tmp_path),
            split_json="",
            transform=transform,
            normalize=get_normalize(),
            mode="rfam_core",
            return_similarity=True,
        )
        real_path = os.path.join(str(tmp_path), "original", "v0", "000.png")
        ds.imgs = [[real_path, 0], [fake_path, 1]]
        ds._build_filename_index()

        def fail_lookup(*_args, **_kwargs):
            raise AssertionError("real target must not load its pair")

        ds._find_pair = fail_lookup
        rgb, freq, label, gt_sim = ds[0]
        assert label == 0.0
        assert isinstance(rgb, tuple) and len(rgb) == 2
        assert isinstance(freq, (list, tuple)) and len(freq) == 2
        assert gt_sim.shape == (2, 25, 25)
        assert torch.all(gt_sim == 1.0)

    def test_fake_similarity_target_is_not_constant(self, tmp_path):
        _, fake_path, _, _ = _make_pair_images(str(tmp_path))
        transform = TwoTransform(
            get_augmentation("DFDC_selim", image_size=32, include_normalize=False)
        )
        ds = BaseDataset(
            root=str(tmp_path),
            split_json="",
            transform=transform,
            normalize=get_normalize(),
            mode="rfam_core",
            return_similarity=True,
        )
        ds.imgs = [[fake_path, 1]]
        ds._build_filename_index()
        ds._real_pair_map = {("v0", "000.png"): os.path.join(
            str(tmp_path), "original", "v0", "000.png"
        )}
        # BaseDataset splits real/fake by handedness; drive the pair map used
        # by _find_pair for label=1 via an explicit override.
        real_path = os.path.join(str(tmp_path), "original", "v0", "000.png")
        ds._find_pair = lambda path, label: real_path

        rgb, freq, label, gt_sim = ds[0]
        assert label == 1.0
        assert gt_sim.shape == (2, 25, 25)
        assert gt_sim.min() < 1.0
        assert gt_sim.max() <= 1.0

    def test_similarity_target_uses_same_replay_as_forged_view(self, tmp_path):
        _, fake_path, real, fake = _make_pair_images(str(tmp_path))
        transform = _RecordingTransform()
        ds = BaseDataset(
            root=str(tmp_path),
            split_json="",
            transform=transform,
            mode="rfam_core",
            return_similarity=True,
        )
        ds.imgs = [[fake_path, 1]]
        ds._build_filename_index()
        real_path = os.path.join(str(tmp_path), "original", "v0", "000.png")
        ds._find_pair = lambda path, label: real_path

        # Drive _similarity_target directly and check exact target semantics:
        # forged/source differ in a quadrant => non-one similarity map.
        rgb, freq, label, gt_sim = ds[0]
        assert label == 1.0
        assert gt_sim.shape == (25, 25)
        assert gt_sim.min() < 1.0
        # The transform saw both the original and its pair, both resized to
        # the same shape before mask computation.
        assert len(transform.shapes) == 2
        assert transform.shapes[0] == transform.shapes[1]


class _FourTupleDataset(Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        k = 2
        sim = torch.full((2, k * k, k * k), float(self.values[idx]))
        # Distinguish view index inside each sample.
        sim[1] = sim[1] + 10.0
        return (
            torch.randn(3, 8, 8),
            torch.randn(3, 8, 8),
            float(idx % 2),
            sim,
        )


class TestCoreTrainerSimilarityBatch:
    def _trainer(self):
        from trainer.rfam_core_trainer import RFAMxCORETrainer

        backbone = XceptionBackbone(fc_in_features=3504, num_classes=2, pretrained=False)
        model = Detector(
            backbone=backbone, fusion=ConcatFusion(), mode="rfam_core", num_classes=2
        )
        trainer = RFAMxCORETrainer(
            model=model,
            train_loader=None,
            val_loader=None,
            optimizer=None,
            loss_composite=None,
            config={"training": {"amp": False}},
        )
        trainer.device = torch.device("cpu")
        return trainer

    def test_process_batch_orders_doubled_similarity_view_major(self):
        trainer = self._trainer()
        dataset = _FourTupleDataset([1.0, 2.0])
        # Build a normal collated batch of 4-tuples with TwoTransform layout.
        samples = [dataset[0], dataset[1]]
        batch = (
            [torch.stack([s[0] for s in samples]), torch.stack([s[0] for s in samples])],
            [torch.stack([s[1] for s in samples]), torch.stack([s[1] for s in samples])],
            torch.tensor([s[2] for s in samples], dtype=torch.float32),
            torch.stack([s[3] for s in samples]),
        )
        rgb, freq, labels, gt_sim = trainer._process_batch(batch)
        assert rgb.shape[0] == 4 and freq.shape[0] == 4 and labels.shape[0] == 4
        assert gt_sim.shape == (4, 4, 4)
        # First two rows are view 0 of samples 0,1; last two rows are view 1.
        assert torch.all(gt_sim[:2, 0, 0] == torch.tensor([1.0, 2.0]))
        assert torch.all(gt_sim[2:, 0, 0] == torch.tensor([11.0, 12.0]))

    def test_process_batch_single_view_similarity_untouched(self):
        trainer = self._trainer()
        samples = [_FourTupleDataset([1.0, 2.0])[0]]
        batch = (
            torch.stack([s[0] for s in samples]),
            torch.stack([s[1] for s in samples]),
            torch.tensor([1.0]),
            torch.stack([samples[0][3][0]]),
        )
        rgb, freq, labels, gt_sim = trainer._process_batch(batch)
        assert rgb.shape == (1, 3, 8, 8)
        assert gt_sim.shape == (1, 4, 4)
