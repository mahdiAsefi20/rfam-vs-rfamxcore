import glob
import json
import os

from datasets.base_dataset import BaseDataset
from registry import DATASETS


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
    ):
        super().__init__(
            root=root,
            split_json=split_json,
            transform=transform,
            freq_cue=freq_cue,
            normalize=normalize,
            mode=mode,
            quality=quality,
        )
        self.manipulation = manipulation

        with open(split_json) as f:
            splits = json.load(f)

        if isinstance(splits, list):
            pairs = splits
        elif isinstance(splits, dict):
            pairs = splits.get(split, splits.get("train", []))
        else:
            pairs = splits
        self.imgs = self._load_split(pairs)
        self._build_pair_maps(pairs)

        self._build_filename_index()

    def _resolve_fake_types(self):
        manip_map = {
            "all": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            "DF": ["Deepfakes"],
            "F2F": ["Face2Face"],
            "FS": ["FaceSwap"],
            "NT": ["NeuralTextures"],
        }
        return manip_map.get(self.manipulation, [self.manipulation])

    def _build_pair_maps(self, pairs):
        """Map every image to its opposite-class pair by (video_id, basename).

        FF++ convention: a fake in ``<fake_type>/<a>_<b>/<frame>.png`` is the
        forged version of video ``<b>``, so its real pair is
        ``original/<b>/<frame>.png``. Matching by basename alone is invalid
        because every video shares the same frame names (``000000.png`` etc.).
        """
        real_map = {}
        fake_map = {}

        for a, b in pairs:
            for fake_type in self._resolve_fake_types():
                for src, tgt in [(a, b), (b, a)]:
                    pattern = os.path.join(self.root, fake_type, f"{src}_{tgt}", "*.png")
                    for path in glob.glob(pattern):
                        fname = os.path.basename(path)
                        real_path = os.path.join(self.root, "original", tgt, fname)
                        if os.path.exists(real_path):
                            real_map[(tgt, fname)] = real_path
                        fake_map[(tgt, fname)] = path

        self._real_pair_map = real_map
        self._fake_pair_map = fake_map

    def _find_pair(self, img_path, label):
        fname = os.path.basename(img_path)
        if label == 1:
            video_id = os.path.basename(os.path.dirname(img_path)).split("_")[-1]
            pair = self._real_pair_map.get((video_id, fname))
        else:
            video_id = os.path.basename(os.path.dirname(img_path))
            pair = self._fake_pair_map.get((video_id, fname))
        if pair is None and label == 1:
            raise FileNotFoundError(
                f"No paired image found for '{fname}' (label={label}) "
                f"in video '{video_id}'. Ensure the paired video is present in the split."
            )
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
