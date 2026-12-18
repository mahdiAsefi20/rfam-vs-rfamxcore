import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image, to_tensor

from registry import DATASETS


def make_mask(forged_image, source_image, label):
    if label == 0:
        return np.zeros(source_image.shape[:2], dtype=np.float32)
    diff = np.abs(forged_image.astype(np.float32) - source_image.astype(np.float32))
    if diff.ndim == 2:
        gray = diff
    elif diff.shape[2] == 1:
        gray = diff[:, :, 0]
    else:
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


def _capture_rng_state():
    """Snapshot the CPU RNGs consumed by torchvision/albumentations transforms."""
    return (random.getstate(), np.random.get_state(), torch.get_rng_state())


def _restore_rng_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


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
        freq_normalize=None,
        rgb_only=False,
        return_paths=False,
        return_similarity=False,
        similarity_patch_size=5,
    ):
        super().__init__()
        self.root = root
        self.split_json = split_json
        self.transform = transform
        self.freq_cue = freq_cue
        self.normalize = normalize
        self.mode = mode
        self.quality = quality
        # Independent normalization for the frequency stream. None means
        # "same as RGB" (legacy behavior).
        self.freq_normalize = freq_normalize
        # RGB-only ablation: frequency stream disabled, both streams carry RGB.
        self.rgb_only = rgb_only
        # Evaluation harness: append the frame path to the non-RFAM tuple so
        # scores can be aggregated to video level. Training keeps the legacy
        # 3-tuple.
        self.return_paths = bool(return_paths)
        # MPSM supervision: append the [k*k, k*k] patch-similarity target
        # (augmentation-aligned to the RGB views) to the rfam_core tuple.
        self.return_similarity = bool(return_similarity)
        self.similarity_patch_size = int(similarity_patch_size)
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

    def _apply_freq_normalize(self, view):
        norm = self.freq_normalize if self.freq_normalize is not None else self.normalize
        if norm is None:
            return view
        if isinstance(view, (list, tuple)):
            return type(view)(norm(v) for v in view)
        return norm(view)

    @staticmethod
    def _clone_view(view):
        if isinstance(view, (list, tuple)):
            return type(view)(v.clone() if torch.is_tensor(v) else v for v in view)
        return view.clone() if torch.is_tensor(view) else view

    @staticmethod
    def _clean_tensor(image):
        """Deterministic [0, 1] float view of the clean (pre-augmentation) image."""
        if isinstance(image, torch.Tensor):
            t = image.detach().cpu()
            if t.dtype == torch.uint8:
                return t.float() / 255.0
            return t.float()
        if isinstance(image, Image.Image):
            return to_tensor(image)
        return torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 255.0

    def _load_image(self, idx):
        """Hook for subclasses to substitute/transform the raw sample image."""
        img_path, _ = self.imgs[idx]
        return Image.open(img_path).convert("RGB")

    def _apply_transform_with_replay(self, image):
        if self.transform is None:
            return image, None
        apply = getattr(self.transform, "apply_with_replay", None)
        if callable(apply):
            return apply(image)
        return self.transform(image), None

    def _augment_like(self, image, replay_info):
        """Apply the same stochastic draw as the original image to a pair."""
        if self.transform is None:
            return image
        replay_fn = getattr(self.transform, "replay", None)
        if callable(replay_fn):
            return replay_fn(image, replay_info)
        # Deterministic fallbacks (e.g. validation Resize+ToTensor).
        return self.transform(image)

    def _augmented_view(self, image):
        view, _ = self._apply_transform_with_replay(image)
        return view

    def _joint_augmented_views(self, image, freq_clean):
        """Apply the augmentation to RGB and frequency with identical randomness.

        The frequency cue is built from the clean image first; replaying the
        same stochastic augmentation on the frequency view keeps both streams
        spatially aligned. The RNG state is rewound between the two calls so
        both draw identical parameters, then left advanced exactly as if the
        transform had run once.
        """
        if self.transform is None:
            return self._clean_tensor(image), freq_clean, None
        freq_pil = to_pil_image(freq_clean.detach().cpu().clamp(0.0, 1.0))
        state = _capture_rng_state()
        rgb_view, replays = self._apply_transform_with_replay(image)
        _restore_rng_state(state)
        freq_view = self.transform(freq_pil)
        return rgb_view, freq_view, replays

    def _dual_stream_views(self, image, return_meta=False):
        """Return the (rgb, freq) views honoring rgb_only / cue configuration.

        Return-tuple conventions per training mode are unchanged; only how the
        two streams are built differs. With ``return_meta=True`` also returns
        the pre-normalization augmented RGB view(s) and the augmentation replay
        state so an MPSM target can be aligned to them.
        """
        if self.rgb_only:
            rgb_view, replays = self._apply_transform_with_replay(image)
            raw_rgb_view = rgb_view
            rgb = self._apply_normalize(rgb_view)
            freq = self._clone_view(rgb)
        elif self.freq_cue is None:
            rgb_view, replays = self._apply_transform_with_replay(image)
            raw_rgb_view = rgb_view
            rgb = self._apply_normalize(rgb_view)
            freq = self._apply_normalize(rgb_view)
        elif getattr(self.freq_cue, "signed", False):
            # Signed residual: run the cue on the already-augmented [0, 1]
            # view. The old path round-trips the cue through PIL to replay the
            # augmentation, which would clamp the residual back to [0, 1] and
            # silently discard the sign. This also matches the reference order
            # (DCT on the augmented image, before normalization). Both streams
            # are spatially identical by construction, so no RNG replay is
            # needed.
            rgb_view, replays = self._apply_transform_with_replay(image)
            raw_rgb_view = rgb_view
            freq_view = self.freq_cue(rgb_view)
            rgb = self._apply_normalize(rgb_view)
            freq = self._apply_freq_normalize(freq_view)
        else:
            clean = self._clean_tensor(image)
            freq_clean = self.freq_cue(clean)
            rgb_view, freq_view, replays = self._joint_augmented_views(image, freq_clean)
            raw_rgb_view = rgb_view
            rgb = self._apply_normalize(rgb_view)
            freq = self._apply_freq_normalize(freq_view)
        if return_meta:
            return rgb, freq, raw_rgb_view, replays
        return rgb, freq

    @staticmethod
    def _view_to_mask_array(view):
        """Convert an augmented image view to HWC float32 in [0, 255]."""
        if isinstance(view, Image.Image):
            return np.asarray(view).astype(np.float32)
        if isinstance(view, torch.Tensor):
            t = view.detach().cpu()
            if t.ndim == 3 and t.shape[0] in (1, 3):
                t = t.permute(1, 2, 0)
            arr = t.numpy()
            if arr.dtype == np.uint8 or np.issubdtype(arr.dtype, np.integer):
                return arr.astype(np.float32)
            return np.clip(arr, 0.0, 1.0).astype(np.float32) * 255.0
        arr = np.asarray(view)
        if np.issubdtype(arr.dtype, np.floating):
            if arr.size and float(np.nanmax(arr)) <= 1.0:
                arr = np.clip(arr, 0.0, 1.0) * 255.0
            return arr.astype(np.float32)
        return arr.astype(np.float32)

    def _similarity_target(self, img_path, label, image, raw_rgb_view, replays):
        """Patch-similarity target aligned with the augmented RGB view(s).

        Real samples have an all-zero forgery mask, so the similarity map is
        all ones and no pair image is loaded. For fake samples the real source
        frame is resized to the forged frame and re-augmented with the exact
        replay state of the RGB pipeline before the mask is computed.
        """
        k = self.similarity_patch_size
        views = list(raw_rgb_view) if isinstance(raw_rgb_view, (list, tuple)) else [
            raw_rgb_view
        ]

        def _ones():
            ones = torch.ones(k * k, k * k, dtype=torch.float32)
            if len(views) == 1:
                return ones
            return torch.stack([ones.clone() for _ in range(len(views))], dim=0)

        if label == 0:
            return _ones()
        pair_path = self._find_pair(img_path, label)
        if pair_path is None:
            return _ones()
        pair_img = Image.open(pair_path).convert("RGB")
        if image.size != pair_img.size:
            pair_img = pair_img.resize(image.size, Image.BILINEAR)
        pair_views_struct = self._augment_like(pair_img, replays)
        pair_views = list(pair_views_struct) if isinstance(
            pair_views_struct, (list, tuple)
        ) else [pair_views_struct]
        if len(pair_views) != len(views):
            raise ValueError(
                f"Replay produced {len(pair_views)} pair views for "
                f"{len(views)} forged views"
            )
        sims = []
        for forged_view, source_view in zip(views, pair_views):
            forged_arr = self._view_to_mask_array(forged_view)
            source_arr = self._view_to_mask_array(source_view)
            if forged_arr.shape[:2] != source_arr.shape[:2]:
                raise ValueError(
                    f"Replayed pair spatial size {source_arr.shape[:2]} does not "
                    f"match forged view {forged_arr.shape[:2]}"
                )
            mask = make_mask(forged_arr, source_arr, label=1)
            sim = make_similarity_map(mask, k)
            sims.append(torch.from_numpy(sim).float())
        if len(sims) == 1:
            return sims[0]
        return torch.stack(sims, dim=0)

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

            rgb, freq = self._dual_stream_views(image)

            return rgb, freq, float(label), sim_tensor, img_path

        if self.return_similarity:
            rgb, freq, raw_rgb_view, replays = self._dual_stream_views(
                image, return_meta=True
            )
            gt_sim = self._similarity_target(
                img_path, label, image, raw_rgb_view, replays
            )
            if self.return_paths:
                return rgb, freq, float(label), gt_sim, img_path
            return rgb, freq, float(label), gt_sim

        rgb, freq = self._dual_stream_views(image)

        if self.return_paths:
            return rgb, freq, float(label), img_path

        return rgb, freq, float(label)

    def __len__(self):
        return len(self.imgs)
