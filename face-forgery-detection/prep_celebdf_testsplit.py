"""One-off: prep ONLY the official Celeb-DF test-split videos."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from tqdm import tqdm

from prep_celebdf import get_detector, process_video
import shutil
import glob

SRC = "/mnt/d/Datasets/Celeb-DF"
DST = "/mnt/d/Datasets/Celeb-DF-frames"
MAX_NUM = 30

lst = os.path.join(SRC, "List_of_testing_videos.txt")
test_videos = pd.read_csv(lst, sep=" ", header=None).values[:, 1].tolist()
print(f"Test videos listed: {len(test_videos)}", flush=True)

det = get_detector()
done, skipped = 0, 0
for rel in tqdm(test_videos):
    rel = rel.replace(".mp4", "")
    src_vid = os.path.join(SRC, rel + ".mp4")
    dst_dir = os.path.join(DST, rel)
    if os.path.isdir(dst_dir) and len(os.listdir(dst_dir)) >= MAX_NUM // 2:
        skipped += 1
        continue
    if not os.path.isfile(src_vid):
        print(f"MISSING: {src_vid}", flush=True)
        continue
    os.makedirs(dst_dir, exist_ok=True)
    process_video(det, src_vid, dst_dir, MAX_NUM)
    # trim to max
    imgs = sorted(os.listdir(dst_dir))
    for img in imgs[MAX_NUM:]:
        os.remove(os.path.join(dst_dir, img))
    done += 1

shutil.copy2(lst, os.path.join(DST, "List_of_testing_videos.txt"))
print(f"Done. prepped={done} skipped_already={skipped}", flush=True)
print(f"Total frames: {len(glob.glob(os.path.join(DST, '*/*/*.png')))}", flush=True)
