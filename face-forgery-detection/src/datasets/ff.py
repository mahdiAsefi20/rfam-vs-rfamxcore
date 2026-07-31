import glob
import json
import os

from datasets.base_dataset import BaseDataset
from registry import DATASETS


@DATASETS.register("ffpp")
class FFppDataset(BaseDataset):
    def __init__(self, root, split_json, transform=None, freq_cue=None,
                 normalize=None, mode="rfam", quality="c23", manipulation="all",
                 split="train"):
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

        self._build_filename_index()

    def _load_split(self, pairs):
        manip_map = {
            "all": ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            "DF": ["Deepfakes"],
            "F2F": ["Face2Face"],
            "FS": ["FaceSwap"],
            "NT": ["NeuralTextures"],
        }
        fake_types = manip_map.get(self.manipulation, [self.manipulation])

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
