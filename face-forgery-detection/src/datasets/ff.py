import glob
import json
import math
import os
import random
from collections import defaultdict

from datasets.base_dataset import BaseDataset
from registry import DATASETS

#: Canonical FF++ forgery-type directories and their short aliases.
MANIPULATION_ALIASES = {
    "DF": "Deepfakes",
    "Deepfakes": "Deepfakes",
    "F2F": "Face2Face",
    "Face2Face": "Face2Face",
    "FS": "FaceSwap",
    "FaceSwap": "FaceSwap",
    "NT": "NeuralTextures",
    "NeuralTextures": "NeuralTextures",
}
ALL_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def resolve_manipulations(manipulation):
    """Expand a manipulation spec (alias or ``all``) to canonical directories."""
    if manipulation is None or manipulation == "all":
        return list(ALL_MANIPULATIONS)
    if isinstance(manipulation, (list, tuple)):
        names = []
        for item in manipulation:
            names.extend(resolve_manipulations(item))
        return list(dict.fromkeys(names))
    if manipulation not in MANIPULATION_ALIASES:
        raise ValueError(
            f"Unknown FF++ manipulation {manipulation!r}: expected one of "
            f"{sorted(MANIPULATION_ALIASES)} or 'all'."
        )
    return [MANIPULATION_ALIASES[manipulation]]


@DATASETS.register("ffpp")
class FFppDataset(BaseDataset):
    def __init__(
        self,
        root,
        split_json,
        transform=None,
        freq_cue=None,
        normalize=None,
        mode="rfam",
        quality="c23",
        manipulation="all",
        split="train",
        balance=None,
        balance_aug=None,
        freq_normalize=None,
        rgb_only=False,
        exclude_manipulation=None,
        return_paths=False,
        return_similarity=False,
        similarity_patch_size=5,
    ):
        super().__init__(
            root=root,
            split_json=split_json,
            transform=transform,
            freq_cue=freq_cue,
            normalize=normalize,
            mode=mode,
            quality=quality,
            freq_normalize=freq_normalize,
            rgb_only=rgb_only,
            return_paths=return_paths,
            return_similarity=return_similarity,
            similarity_patch_size=similarity_patch_size,
        )
        self.manipulation = manipulation
        #: LOMO hold-out: this forgery type is removed from the requested set.
        #: None keeps the legacy behaviour (all / one manipulation).
        self.exclude_manipulation = exclude_manipulation
        self.split = split
        self.balance = balance
        self.balance_aug = balance_aug
        self._balance_copy_indices = set()

        with open(split_json) as f:
            splits = json.load(f)

        if isinstance(splits, list):
            pairs = splits
        elif isinstance(splits, dict):
            pairs = splits.get(split, splits.get("train", []))
        else:
            pairs = splits
        self.imgs = self._load_split(pairs)
        if self.balance and split == "train":
            self._apply_balance()
        self._build_pair_maps(pairs)

        self._build_filename_index()

    def _resolve_fake_types(self):
        requested = resolve_manipulations(self.manipulation)
        if self.exclude_manipulation:
            excluded = set(resolve_manipulations(self.exclude_manipulation))
            requested = [m for m in requested if m not in excluded]
            if not requested:
                raise ValueError(
                    "dataset.holdout_manipulation removes every requested "
                    f"manipulation: manipulation={self.manipulation!r}, "
                    f"exclude={self.exclude_manipulation!r}. Evaluate the "
                    "hold-out with manipulation=<holdout> and no exclusion."
                )
        return requested

    def _build_pair_maps(self, pairs):
        """Map every image to its opposite-class pair by (video_id, basename).

        Convention (verified empirically on this dataset, 48/48 frames across
        all four manipulations): a fake in ``<fake_type>/<a>_<b>/<frame>.png``
        is the forged version of video ``<a>`` (its background matches
        ``original/<a>``), so its real pair is ``original/<a>/<frame>.png``.
        Matching by basename alone is invalid because every video shares the
        same frame names (``000000.png`` etc.).
        """
        real_map = {}
        fake_map = {}

        for a, b in pairs:
            for fake_type in self._resolve_fake_types():
                for src, tgt in [(a, b), (b, a)]:
                    pattern = os.path.join(self.root, fake_type, f"{src}_{tgt}", "*.png")
                    for path in glob.glob(pattern):
                        fname = os.path.basename(path)
                        real_path = os.path.join(self.root, "original", src, fname)
                        if os.path.exists(real_path):
                            real_map[(src, fname)] = real_path
                        fake_map[(src, fname)] = path

        self._real_pair_map = real_map
        self._fake_pair_map = fake_map

    def _find_pair(self, img_path, label):
        fname = os.path.basename(img_path)
        if label == 1:
            video_id = os.path.basename(os.path.dirname(img_path)).split("_")[0]
            pair = self._real_pair_map.get((video_id, fname))
        else:
            video_id = os.path.basename(os.path.dirname(img_path))
            pair = self._fake_pair_map.get((video_id, fname))
        return pair

    def _load_split(self, pairs):
        fake_types = self._resolve_fake_types()

        fake_set = set()
        fake_imgs = []
        real_imgs = []

        for a, b in pairs:
            for fake_type in fake_types:
                for pair in [(a, b), (b, a)]:
                    pattern = os.path.join(
                        self.root,
                        fake_type,
                        "{}_{}".format(*pair),
                        "*.png",
                    )
                    for path in glob.glob(pattern):
                        if not os.path.exists(
                            os.path.join(
                                self.root,
                                "original",
                                pair[0],
                                os.path.basename(path),
                            )
                        ):
                            continue
                        fake_imgs.append([path, 1])
                        fake_set.add(os.path.basename(path))

            for vid in [a, b]:
                pattern = os.path.join(
                    self.root,
                    "original",
                    vid,
                    "*.png",
                )
                for path in glob.glob(pattern):
                    if os.path.basename(path) in fake_set:
                        real_imgs.append([path, 0])

        return fake_imgs + real_imgs

    def _apply_balance(self):
        """Balance the train split to a 1:1 real/fake ratio.

        Real images are repeated ``real_duplicates`` times; every copy after
        the first is augmented with ``balance_aug`` at load time (via
        ``_load_image``) so it is a genuinely new image independent of the
        pipeline augmentation. Forged images are subsampled per (video_id,
        frame): each real frame keeps ``ceil(count / 2)`` of its forged
        versions (exactly 2 of 4 with all four manipulations).
        """
        rng = random.Random(self.balance.get("seed", 42))
        real_duplicates = int(self.balance.get("real_duplicates", 2))
        keep_ratio = float(self.balance.get("fake_keep_ratio", 0.5))

        real_imgs = [entry for entry in self.imgs if entry[1] == 0]
        fake_imgs = [entry for entry in self.imgs if entry[1] == 1]

        fake_by_frame = defaultdict(list)
        for entry in fake_imgs:
            video_id = os.path.basename(os.path.dirname(entry[0])).split("_")[0]
            fake_by_frame[(video_id, os.path.basename(entry[0]))].append(entry)

        kept_fakes = []
        for frame_entries in fake_by_frame.values():
            keep = max(1, math.ceil(len(frame_entries) * keep_ratio))
            kept_fakes.extend(rng.sample(frame_entries, keep))

        balanced_real = []
        for copy_index in range(real_duplicates):
            start = len(balanced_real)
            balanced_real.extend(real_imgs)
            if copy_index > 0:
                self._balance_copy_indices.update(range(start, len(balanced_real)))

        self.imgs = balanced_real + kept_fakes

    def _load_image(self, idx):
        image = super()._load_image(idx)
        if idx in self._balance_copy_indices and self.balance_aug is not None:
            image = self.balance_aug(image)
        return image
