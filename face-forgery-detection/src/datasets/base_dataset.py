import math
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from registry import DATASETS


def make_mask(forged_image, source_image, label):
    if label == 0:
        return np.zeros(source_image.shape[:2], dtype=np.float32)
    diff = np.abs(forged_image.astype(np.float32) - source_image.astype(np.float32))
    gray = 0.299 * diff[:, :, 0] + 0.587 * diff[:, :, 1] + 0.114 * diff[:, :, 2]
    normalized = gray / 255.0
    binary_mask = (normalized > 0.15).astype(np.float32)
    return binary_mask


def make_similarity_map(mask_img, k):
    h, w = mask_img.shape
    patch_h = math.ceil(h / k)
    patch_w = math.ceil(w / k)
    pad_h = k * patch_h - h
    pad_w = k * patch_w - w
    mask_padded = np.pad(mask_img, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    patches = mask_padded.reshape(k, patch_h, k, patch_w)
    p_matrix = np.mean(patches, axis=(1, 3))
    p_vector = p_matrix.flatten()
    diff = p_vector[:, np.newaxis] - p_vector[np.newaxis, :]
    sim = 1 - diff**2
    return sim


@DATASETS.register("base")
class BaseDataset(Dataset):
    def __init__(
        self,
        root,
        split_json,
        transform=None,
        freq_cue=None,
        normalize=None,
        mode="rfam",
        quality="c23",
    ):
        super().__init__()
        self.root = root
        self.split_json = split_json
        self.transform = transform
        self.freq_cue = freq_cue
        self.normalize = normalize
        self.mode = mode
        self.quality = quality
        self.imgs = []
        self._filename_to_path = {}

    def _build_filename_index(self):
        self._filename_to_path = {}
        for img_path, label in self.imgs:
            fname = os.path.basename(img_path)
            if label not in self._filename_to_path:
                self._filename_to_path[label] = {}
            self._filename_to_path[label][fname] = img_path

    def _find_pair(self, img_path, label):
        fname = os.path.basename(img_path)
        pair_label = 1 - label
        label_index = self._filename_to_path.get(pair_label, {})
        if fname in label_index:
            return label_index[fname]
        raise FileNotFoundError(
            f"No paired image found for '{fname}' (label={label}) "
            f"in opposite class (label={pair_label}). "
            "Ensure the same filename exists in both real and fake directories."
        )

    def _apply_normalize(self, view):
        if self.normalize is None:
            return view
        if isinstance(view, (list, tuple)):
            return type(view)(self.normalize(v) for v in view)
        return self.normalize(view)

    def _load_image(self, idx):
        """Hook for subclasses to substitute/transform the raw sample image."""
        img_path, _ = self.imgs[idx]
        return Image.open(img_path).convert("RGB")

    def _augmented_view(self, image):
        return self.transform(image) if self.transform else image

    def __getitem__(self, idx):
        img_path, label = self.imgs[idx]
        image = self._load_image(idx)

        if self.mode == "rfam":
            pair_path = self._find_pair(img_path, label)
            np_image = np.array(image)
            if pair_path is None:
                binary_mask = np.zeros(np_image.shape[:2], dtype=np.float32)
            else:
                pair_img = Image.open(pair_path).convert("RGB")
                if image.size != pair_img.size:
                    pair_img = pair_img.resize(image.size, Image.BILINEAR)
                np_pair_img = np.array(pair_img)
                binary_mask = make_mask(np_image, np_pair_img, label)
            similarity_map = make_similarity_map(binary_mask, 5)
            sim_tensor = torch.from_numpy(similarity_map).float()
            sim_tensor = sim_tensor.view(similarity_map.shape[0], similarity_map.shape[1])

            rgb_view = self._augmented_view(image)
            freq = self.freq_cue(rgb_view) if self.freq_cue else rgb_view
            rgb = self._apply_normalize(rgb_view)
            freq = self._apply_normalize(freq)

            return rgb, freq, float(label), sim_tensor, img_path

        rgb_view = self._augmented_view(image)
        freq = self.freq_cue(rgb_view) if self.freq_cue else rgb_view
        rgb = self._apply_normalize(rgb_view)
        freq = self._apply_normalize(freq)

        return rgb, freq, float(label)

    def __len__(self):
        return len(self.imgs)
