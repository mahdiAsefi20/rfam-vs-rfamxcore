import random

import albumentations as A
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from albumentations.pytorch import ToTensorV2
from PIL import Image


class _OneOfTrans:
    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        return self.base_transforms[random.randint(0, len(self.base_transforms) - 1)](x)


class _AlbumentationsAug:
    """Adapts an albumentations Compose to the repo's PIL/numpy-in, tensor-out convention.

    Keeps the ``transforms.Compose``-style single-callable contract so
    ``TwoTransform`` and the datasets work unchanged. The underlying compose is
    an ``A.ReplayCompose`` so the exact stochastic draw applied to an image can
    be replayed on its paired image (needed for augmentation-aligned MPSM
    similarity targets).
    """

    def __init__(self, compose):
        import copy

        self.compose = compose
        # The public ``compose`` stays the plain A.Compose so callers/tests can
        # inspect or reuse its stages; runtime calls use a deep-copied
        # ReplayCompose so transforms are not left in deterministic-replay mode.
        if isinstance(compose, A.ReplayCompose):
            self._runtime_compose = compose
        elif isinstance(compose, A.Compose) and hasattr(compose, "transforms"):
            self._runtime_compose = A.ReplayCompose(
                copy.deepcopy(list(compose.transforms))
            )
        else:
            self._runtime_compose = compose

    @staticmethod
    def _to_input(x):
        if isinstance(x, Image.Image):
            return np.asarray(x)
        return x

    @staticmethod
    def _to_tensor(result):
        tensor = result["image"] if isinstance(result, dict) else result
        if tensor.dtype == torch.uint8:
            tensor = tensor.float().div_(255.0)
        return tensor

    def __call__(self, x):
        out = self._runtime_compose(image=self._to_input(x))
        return self._to_tensor(out)

    def apply_with_replay(self, x):
        out = self._runtime_compose(image=self._to_input(x))
        replay = out.get("replay") if isinstance(out, dict) else None
        return self._to_tensor(out), replay

    def replay(self, x, replay_info):
        if replay_info is None:
            return self(x)
        out = A.ReplayCompose.replay(replay_info, image=self._to_input(x))
        return self._to_tensor(out)

    @property
    def replay_compose(self):
        return self._runtime_compose


def _dfdc_selim_pipeline(image_size, mean, std, include_normalize):
    """Official CORE ``transform.py`` DFDC_selim augmentation (albumentations)."""
    stages = [
        A.ImageCompression(quality_range=(60, 100), p=0.5),
        A.GaussNoise(p=0.1),
        A.GaussianBlur(blur_limit=3, p=0.05),
        A.HorizontalFlip(),
        A.OneOf([
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_CUBIC),
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_AREA),
            A.LongestMaxSize(max_size=image_size, interpolation=cv2.INTER_LINEAR),
        ], p=1.0),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
        ),
        A.OneOf([
            A.RandomBrightnessContrast(),
            A.FancyPCA(),
            A.HueSaturationValue(),
        ], p=0.7),
        A.ToGray(p=0.2),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
            p=0.5,
        ),
    ]
    if include_normalize:
        stages.append(A.Normalize(mean=mean, std=std))
    stages.append(ToTensorV2())
    return _AlbumentationsAug(A.Compose(stages))


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]
_025_MEAN = [0.5, 0.5, 0.5]
_025_STD = [0.5, 0.5, 0.5]
_UNIT_MEAN = [0, 0, 0]
_UNIT_STD = [1, 1, 1]


def _norm_params(norm):
    if norm == "imagenet":
        return _IMAGENET_MEAN, _IMAGENET_STD
    if norm == "0.5":
        return _025_MEAN, _025_STD
    return _UNIT_MEAN, _UNIT_STD


def get_normalize(norm="imagenet"):
    """The channel-wise Normalize applied to both the RGB and frequency views."""
    mean, std = _norm_params(norm)
    return transforms.Normalize(mean=mean, std=std)


def _base_pipeline(image_size, mean, std, include_normalize=True):
    steps = [
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ]
    if include_normalize:
        steps.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(steps)


def get_balance_augmentation(image_size=299):
    """Stochastic PIL-in/PIL-out transform that materializes the extra real
    copies for class balancing, independent of the pipeline augmentation.

    Keeps the image a PIL image so the pipeline augmentation (even ``None``)
    still runs on it afterwards.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ])


def get_augmentation(name, image_size=299, norm="imagenet", include_normalize=True):
    mean, std = _norm_params(norm)

    if name == "None":
        return _base_pipeline(image_size, mean, std, include_normalize)

    if name == "RE":
        steps = [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.8, scale=(0.02, 0.20), ratio=(0.5, 2.0), inplace=True),
        ]
        if include_normalize:
            steps.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(steps)

    if name == "RandCrop":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(1 / 1.3, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
        if include_normalize:
            steps.append(transforms.Normalize(mean=mean, std=std))
        return transforms.Compose(steps)

    if name == "RaAug":
        n_aug = _base_pipeline(image_size, mean, std, include_normalize)
        re_aug = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.RandomErasing(p=1.0, scale=(0.02, 0.20), ratio=(0.5, 2.0)),
        ])
        rc_aug = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(1 / 1.3, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        if include_normalize:
            re_aug = transforms.Compose(
                list(re_aug.transforms) + [transforms.Normalize(mean=mean, std=std)]
            )
            rc_aug = transforms.Compose(
                list(rc_aug.transforms) + [transforms.Normalize(mean=mean, std=std)]
            )
        return _OneOfTrans([n_aug, re_aug, rc_aug])

    if name == "DFDC_selim":
        return _dfdc_selim_pipeline(image_size, mean, std, include_normalize)

    raise ValueError(f"Unknown augmentation name: '{name}'")
