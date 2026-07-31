"""DFDC_selim must be the official CORE transform.py albumentations pipeline.

Regression tests for issue 17: the torchvision approximation (Resize,
RandomHorizontalFlip, ColorJitter, RandomGrayscale, RandomAffine) lacked the
JPEG compression, noise, and blur that decorrelate the two views for the
rfam_core consistency loss.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from transforms.augmentations import get_augmentation

A = pytest.importorskip("albumentations")
import cv2  # noqa: E402


def _gradient_image(seed=0, size=320):
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size / 2, size / 2
    r = np.sqrt(((xx - cx) / (size * 0.6)) ** 2 + ((yy - cy) / (size * 0.6)) ** 2)
    freq = rng.uniform(0.8, 1.6)
    img = np.cos(freq * r) * np.exp(-1.5 * r)
    arr = np.clip(128 + 100 * img, 0, 255).astype(np.uint8)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(rgb)


class TestDFDCSelimStages:
    def test_pipeline_matches_official_core_transform(self):
        aug = get_augmentation("DFDC_selim", image_size=299)
        stages = aug.compose.transforms

        assert isinstance(stages[0], A.ImageCompression)
        assert stages[0].quality_range == (60, 100)
        assert stages[0].p == 0.5

        assert isinstance(stages[1], A.GaussNoise)
        assert stages[1].p == 0.1

        assert isinstance(stages[2], A.GaussianBlur)
        assert stages[2].p == 0.05

        assert isinstance(stages[3], A.HorizontalFlip)

        assert isinstance(stages[4], A.OneOf)
        assert stages[4].p == 1.0
        resize_ops = stages[4].transforms
        assert all(isinstance(t, A.LongestMaxSize) for t in resize_ops)
        assert {t.interpolation for t in resize_ops} == {
            cv2.INTER_CUBIC,
            cv2.INTER_AREA,
            cv2.INTER_LINEAR,
        }

        assert isinstance(stages[5], A.PadIfNeeded)
        assert stages[5].min_height == 299
        assert stages[5].min_width == 299
        assert stages[5].border_mode == cv2.BORDER_CONSTANT

        assert isinstance(stages[6], A.OneOf)
        assert stages[6].p == 0.7
        photometric_ops = stages[6].transforms
        assert {type(t) for t in photometric_ops} == {
            A.RandomBrightnessContrast,
            A.FancyPCA,
            A.HueSaturationValue,
        }

        assert isinstance(stages[7], A.ToGray)
        assert stages[7].p == 0.2

        assert isinstance(stages[8], A.ShiftScaleRotate)
        assert stages[8].p == 0.5
        assert stages[8].shift_limit_x == (-0.1, 0.1)
        assert stages[8].shift_limit_y == (-0.1, 0.1)
        assert stages[8].scale_limit == (0.8, 1.2)
        assert stages[8].rotate_limit == (-10.0, 10.0)

        assert isinstance(stages[9], A.Normalize)
        assert stages[9].mean == (0.485, 0.456, 0.406)
        assert stages[9].std == (0.229, 0.224, 0.225)


class TestDFDCSelimJpegPath:
    def test_jpeg_stage_alone_alters_pixels(self):
        image = _gradient_image(seed=1)
        arr = np.asarray(image)
        jpeg = A.ImageCompression(quality_range=(60, 100), p=1.0)
        out = jpeg(image=arr)["image"]
        assert not np.array_equal(out, arr)

    def test_seeded_pipeline_differs_from_no_compression_variant(self):
        aug = get_augmentation("DFDC_selim", image_size=299)
        with_compression = A.Compose(aug.compose.transforms, seed=7)
        without_compression = A.Compose(
            [t for t in aug.compose.transforms if not isinstance(t, A.ImageCompression)],
            seed=7,
        )
        image = np.asarray(_gradient_image(seed=2))
        differ = False
        for _ in range(10):
            out_with = with_compression(image=image)["image"]
            out_without = without_compression(image=image)["image"]
            if not torch.equal(out_with, out_without):
                differ = True
                break
        assert differ, "pipeline without the JPEG stage must diverge from the full pipeline"


class TestDFDCSelimOutput:
    def test_output_shape_dtype_range(self):
        transform = get_augmentation("DFDC_selim", image_size=299)
        x = Image.fromarray(np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8))
        out = transform(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, 299, 299)
        assert out.dtype == torch.float32
        assert out.min() < -1.0, "output must be ImageNet-normalized, not unit-range"
        assert out.max() - out.min() > 2.0

    def test_without_normalize_is_unit_range(self):
        transform = get_augmentation("DFDC_selim", image_size=64, include_normalize=False)
        x = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        out = transform(x)
        assert out.shape == (3, 64, 64)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_accepts_numpy_array_input(self):
        transform = get_augmentation("DFDC_selim", image_size=299)
        arr = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        out = transform(arr)
        assert out.shape == (3, 299, 299)


class TestDFDCSelimTwoTransform:
    def test_two_views_are_full_sized_float_tensors(self):
        from transforms.two_transform import TwoTransform

        two = TwoTransform(get_augmentation("DFDC_selim", image_size=299))
        v1, v2 = two(Image.fromarray(np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)))
        assert v1.shape == (3, 299, 299)
        assert v2.shape == (3, 299, 299)
        assert v1.dtype == torch.float32
        assert v2.dtype == torch.float32

    def test_two_views_actually_differ(self):
        from transforms.two_transform import TwoTransform

        two = TwoTransform(get_augmentation("DFDC_selim", image_size=299))
        v1, v2 = two(_gradient_image(seed=0))
        assert not torch.equal(v1, v2)


class TestDFDCSelimDecorrelation:
    def test_two_draws_decorrelate_in_pretrained_feature_space(self):
        extractor = _pretrained_xception_features()
        from transforms.two_transform import TwoTransform

        two = TwoTransform(get_augmentation("DFDC_selim", image_size=299))

        cosines = []
        with torch.no_grad():
            for seed in range(8):
                v1, v2 = two(_gradient_image(seed=seed))
                f1 = extractor(v1.unsqueeze(0)).flatten()
                f2 = extractor(v2.unsqueeze(0)).flatten()
                cosines.append(
                    torch.nn.functional.cosine_similarity(f1, f2, dim=0).item()
                )
        assert float(np.mean(cosines)) < 0.95, f"views not decorrelated: cosines={cosines}"
        assert float(np.median(cosines)) < 0.95, f"views not decorrelated: cosines={cosines}"


class TestDFDCSelimDatasetPath:
    def test_rfam_core_dataset_path_with_two_transform(self, tmp_path):
        from torch.utils.data import DataLoader

        from datasets.base_dataset import BaseDataset
        from frequency.dct import FrequencyCue
        from transforms.two_transform import TwoTransform

        rng = np.random.RandomState(0)
        for i in range(4):
            img = Image.fromarray(rng.randint(0, 255, (400, 300, 3), dtype=np.uint8))
            img.save(tmp_path / f"img{i}.png")

        transform = TwoTransform(get_augmentation("DFDC_selim", include_normalize=False))
        from transforms.augmentations import get_normalize

        ds = BaseDataset(
            root=str(tmp_path),
            split_json="",
            transform=transform,
            freq_cue=FrequencyCue(alpha=0.33, mode="highpass"),
            normalize=get_normalize(),
            mode="rfam_core",
        )
        ds.imgs = [[str(tmp_path / f"img{i}.png"), float(i % 2)] for i in range(4)]
        loader = DataLoader(ds, batch_size=2, shuffle=False)
        rgb, freq, label = next(iter(loader))
        views = torch.cat(rgb, dim=0)
        freq_views = torch.cat(freq, dim=0)
        assert torch.equal(torch.cat([label, label], dim=0), torch.tensor([0.0, 1.0, 0.0, 1.0]))
        assert views.shape == (4, 3, 299, 299)
        assert views.dtype == torch.float32
        assert freq_views.shape == (4, 3, 299, 299)
        assert views.min() < -1.0, "views must be ImageNet-normalized"
        assert views.min() >= -4.0 and views.max() <= 5.0


def _pretrained_xception_features():
    import torch.utils.model_zoo as model_zoo

    from models.backbones.xception import XceptionBackbone, model_urls

    try:
        state_dict = model_zoo.load_url(model_urls["xception"])
    except Exception as exc:
        pytest.skip(f"pretrained Xception weights unavailable: {exc}")
    backbone = XceptionBackbone(fc_in_features=2048, num_classes=2, pretrained=False)
    filtered = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
    backbone.load_state_dict(filtered, strict=False)
    backbone.eval()
    return backbone._features
