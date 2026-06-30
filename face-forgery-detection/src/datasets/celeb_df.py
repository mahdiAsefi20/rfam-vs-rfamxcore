import glob
import os

import pandas as pd

from datasets.base_dataset import BaseDataset
from registry import DATASETS


@DATASETS.register("celebdf")
class CelebDFDataset(BaseDataset):
    def __init__(self, root, split_json=None, transform=None, freq_cue=None,
                 mode="rfam", quality="c23"):
        super().__init__(
            root=root,
            split_json=split_json,
            transform=transform,
            freq_cue=freq_cue,
            mode=mode,
            quality=quality,
        )

        csv_path = os.path.join(root, "List_of_testing_videos.txt")
        test_videos = set(
            t.replace(".mp4", "")
            for t in pd.read_csv(csv_path, sep=" ", header=None).values[:, 1].tolist()
        )
        train_videos = sorted(
            set(
                t.replace(root + "/", "")
                for t in glob.glob(os.path.join(root, "*/*"))
                if os.path.isdir(t)
            )
            - test_videos
        )

        fake_imgs = []
        real_imgs = []
        for video in train_videos:
            frames = glob.glob(os.path.join(root, video, "*.png"))
            if "real" in video:
                real_imgs.extend([p, 0] for p in frames)
            else:
                fake_imgs.extend([p, 1] for p in frames)

        self.imgs = fake_imgs + real_imgs
        self._build_filename_index()
