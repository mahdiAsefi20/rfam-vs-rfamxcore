import random

import torchvision.transforms as transforms


class _OneOfTrans:
    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        return self.base_transforms[random.randint(0, len(self.base_transforms) - 1)](x)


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


def _base_pipeline(image_size, mean, std):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_augmentation(name, image_size=299, norm="imagenet"):
    mean, std = _norm_params(norm)

    if name == "None":
        return _base_pipeline(image_size, mean, std)

    if name == "RE":
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.8, scale=(0.02, 0.20), ratio=(0.5, 2.0), inplace=True),
            transforms.Normalize(mean=mean, std=std),
        ])

    if name == "RandCrop":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(1 / 1.3, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    if name == "RaAug":
        n_aug = _base_pipeline(image_size, mean, std)
        re_aug = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.RandomErasing(p=1.0, scale=(0.02, 0.20), ratio=(0.5, 2.0)),
            transforms.Normalize(mean=mean, std=std),
        ])
        rc_aug = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(1 / 1.3, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        return _OneOfTrans([n_aug, re_aug, rc_aug])

    if name == "DFDC_selim":
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    raise ValueError(f"Unknown augmentation name: '{name}'")
