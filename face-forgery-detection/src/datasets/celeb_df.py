import glob
import os

import pandas as pd

from datasets.base_dataset import BaseDataset
from registry import DATASETS


@DATASETS.register("celebdf")
class CelebDFDataset(BaseDataset):
    def __init__(self, root, split_json=None, transform=None, freq_cue=None,
                 normalize=None, mode="rfam", quality="c23", split="train",
                 freq_normalize=None, rgb_only=False, return_paths=False):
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
        )

        all_videos = sorted(
            t.replace(root + "/", "")
            for t in glob.glob(os.path.join(root, "*/*"))
            if os.path.isdir(t)
        )

        csv_path = os.path.join(root, "List_of_testing_videos.txt")
        if os.path.isfile(csv_path):
            test_videos = set(
                t.replace(".mp4", "")
                for t in pd.read_csv(csv_path, sep=" ", header=None).values[:, 1].tolist()
            )
        else:
            test_videos = set()

        if split == "test":
            selected = sorted(v for v in all_videos if v in test_videos)
        elif split == "all":
            selected = all_videos
        else:
            selected = sorted(set(all_videos) - test_videos)

        fake_imgs = []
        real_imgs = []
        for video in selected:
            frames = glob.glob(os.path.join(root, video, "*.png"))
            if "real" in video:
                real_imgs.extend([p, 0] for p in frames)
            else:
                fake_imgs.extend([p, 1] for p in frames)

        self.imgs = fake_imgs + real_imgs
        self._build_filename_index()
