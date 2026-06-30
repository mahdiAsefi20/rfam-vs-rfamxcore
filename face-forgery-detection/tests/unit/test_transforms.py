import numpy as np
import pytest
from PIL import Image

from transforms.augmentations import get_augmentation
from transforms.two_transform import TwoTransform


class TestTwoTransform:
    def test_returns_two_views(self):
        transform = get_augmentation("None", image_size=64)
        two = TwoTransform(transform)
        x = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        v1, v2 = two(x)
        assert v1.shape == (3, 64, 64)
        assert v2.shape == (3, 64, 64)

    def test_views_are_independent(self):
        transform = get_augmentation("RandCrop", image_size=64)
        two = TwoTransform(transform)
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[:, :50] = 255
        x = Image.fromarray(arr)
        v1, v2 = two(x)
        diff = (v1 - v2).abs().mean().item()
        assert diff > 0, "TwoTransform should produce different augmentations"


class TestAugmentationOutputShapes:
    @pytest.mark.parametrize("name", ["None", "RE", "RandCrop", "RaAug", "DFDC_selim"])
    def test_output_shape(self, name):
        transform = get_augmentation(name, image_size=64)
        x = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        out = transform(x)
        assert out.shape == (3, 64, 64), f"{name} produced shape {out.shape}"

    def test_none_still_applies_totensor_normalize(self):
        transform = get_augmentation("None", image_size=64)
        x = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        out = transform(x)
        assert out.dtype.is_floating_point
        assert out.shape == (3, 64, 64)

    def test_custom_image_size(self):
        transform = get_augmentation("None", image_size=128)
        x = Image.fromarray(np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8))
        out = transform(x)
        assert out.shape == (3, 128, 128)

    @pytest.mark.parametrize("norm", ["imagenet", "0.5", "none"])
    def test_norm_modes(self, norm):
        transform = get_augmentation("None", image_size=32, norm=norm)
        x = Image.fromarray(np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8))
        out = transform(x)
        assert out.shape == (3, 32, 32)


class TestAugmentationErrors:
    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown augmentation"):
            get_augmentation("NonExistent", image_size=64)
