"""
Preprocessing Celeb-DF videos to face-cropped frames.
1. Sample frames at ~3 fps
2. Detect and crop largest face (MTCNN)
3. Save as numbered PNGs in directory structure expected by CelebDFDataset
"""
import argparse
import glob
import os
import shutil
import warnings

import cv2
import numpy as np
import torch
from facenet_pytorch.models.mtcnn import MTCNN
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)

CROP_NAME_PATTERN = "{:06d}.png"
EXPAND_RATIO = 0.15
BATCH_SIZE = 32


def get_detector():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    face_detector = MTCNN(
        margin=0,
        thresholds=[0.60, 0.60, 0.60],
        device=device,
        select_largest=True,
        keep_all=True,
    )
    return face_detector


def adjust_bbox_ratio(bbox, avg_ratio, enlarge=False):
    xmin, ymin, xmax, ymax = bbox
    x_len = xmax - xmin
    y_len = ymax - ymin
    ratio = x_len / y_len
    if ratio == avg_ratio:
        return bbox
    elif ratio > avg_ratio:
        if enlarge:
            r_y_len = x_len / avg_ratio
            ymin -= (r_y_len - y_len) / 2
            ymax = ymin + r_y_len
        else:
            r_x_len = y_len * avg_ratio
            xmin += (x_len - r_x_len) / 2
            xmax = xmin + r_x_len
    else:
        if enlarge:
            r_x_len = y_len * avg_ratio
            xmin -= (r_x_len - x_len) / 2
            xmax = xmin + r_x_len
        else:
            r_y_len = x_len / avg_ratio
            ymin += (y_len - r_y_len) / 2
            ymax = ymin + r_y_len
    rect_ratio = (xmax - xmin) / (ymax - ymin)
    assert abs(rect_ratio - avg_ratio) < 0.1
    return [xmin, ymin, xmax, ymax]


def process_video(face_detector, video_path, crop_dir, max_num):
    capture = cv2.VideoCapture(video_path)

    video_fps = int(capture.get(cv2.CAP_PROP_FPS))
    space = max(video_fps // 3, 1)
    frames_num = min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), space * max_num)

    batch_indices = []
    batch_frames = []
    idx = 0
    while idx < frames_num:
        capture.grab()
        if idx % space == 0:
            success, frame = capture.retrieve()
            if not success:
                idx += 1
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            batch_indices.append(idx)
            batch_frames.append(frame)

        if len(batch_frames) == BATCH_SIZE or (
            idx == frames_num - 1 and len(batch_frames) > 0
        ):
            boxes, probs, points = face_detector.detect(batch_frames, landmarks=True)
            n_frame = len(batch_frames)
            for i in range(n_frame):
                frame = cv2.cvtColor(np.asarray(batch_frames[i]), cv2.COLOR_RGB2BGR)
                frame_idx = batch_indices[i]
                frame_boxes = boxes[i]
                if frame_boxes is None:
                    continue
                n_face = frame_boxes.shape[0]
                for j in range(n_face):
                    ori_boxes = frame_boxes[j]
                    square_box = adjust_bbox_ratio(ori_boxes, 1.0, enlarge=True)
                    square_box = [int(x) for x in square_box]
                    xmin, ymin, xmax, ymax = square_box

                    h, w, _ = frame.shape
                    x_w = xmax - xmin
                    ymax = ymin + x_w
                    pad = int(x_w * EXPAND_RATIO)
                    ymin = max(ymin - pad, 0)
                    ymax = min(ymax + pad, h)
                    xmin = max(xmin - pad, 0)
                    xmax = min(xmax + pad, w)
                    x_w = xmax - xmin
                    y_w = ymax - ymin
                    if x_w < y_w:
                        ymin = ymin + (y_w - x_w)
                    elif x_w > y_w:
                        xmin = xmin + (x_w - y_w)
                    assert ymax - ymin == xmax - xmin
                    crop = frame[ymin:ymax, xmin:xmax]
                    crop_p = os.path.join(crop_dir, CROP_NAME_PATTERN.format(frame_idx))
                    cv2.imwrite(crop_p, crop)
                    break

            batch_indices = []
            batch_frames = []

        idx += 1

    capture.release()


def main(args):
    face_detector = get_detector()

    categories = ["Celeb-real", "Celeb-synthesis", "YouTube-real"]
    total_videos = 0
    processed = 0

    for category in categories:
        src_category = os.path.join(args.src_root, category)
        if not os.path.isdir(src_category):
            print(f"Skipping {category} (not found)")
            continue

        videos = sorted(glob.glob(os.path.join(src_category, "*.mp4")))
        total_videos += len(videos)
        print(f"\n{category}: {len(videos)} videos")

        for video_path in tqdm(videos, desc=category):
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            dst_dir = os.path.join(args.dst_root, category, video_name)

            if os.path.isdir(dst_dir) and len(os.listdir(dst_dir)) >= args.max_num // 2:
                continue

            os.makedirs(dst_dir, exist_ok=True)
            process_video(face_detector, video_path, dst_dir, args.max_num)

            n_frames = len(os.listdir(dst_dir))
            if n_frames > args.max_num:
                imgs = sorted(os.listdir(dst_dir))
                for img in imgs[args.max_num :]:
                    os.remove(os.path.join(dst_dir, img))

            processed += 1

    # Copy List_of_testing_videos.txt
    src_list = os.path.join(args.src_root, "List_of_testing_videos.txt")
    dst_list = os.path.join(args.dst_root, "List_of_testing_videos.txt")
    if os.path.isfile(src_list):
        shutil.copy2(src_list, dst_list)
        print(f"\nCopied List_of_testing_videos.txt to {args.dst_root}")

    print(f"\nDone. Processed {processed}/{total_videos} videos.")
    print(f"Output: {args.dst_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Celeb-DF video to face-cropped frames")
    parser.add_argument("--src-root", type=str, default="/mnt/d/Datasets/Celeb-DF",
                        help="Source Celeb-DF root with Celeb-real/, Celeb-synthesis/, YouTube-real/")
    parser.add_argument("--dst-root", type=str, default="/mnt/d/Datasets/Celeb-DF-frames",
                        help="Output directory for extracted frames")
    parser.add_argument("--max-num", type=int, default=30,
                        help="Max frames to extract per video")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for MTCNN face detection")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU ID")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    main(args)
