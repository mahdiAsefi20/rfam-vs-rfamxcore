#!/usr/bin/env python
"""Score RFAM-Core checkpoints on the pre-processed Celeb-DF v2 test frames.

Reproduces the CORE frame-level protocol used for
`outputs/celebdf_v2_full_summary.json`: every frame of every test video, 299 px,
MTCNN-cropped frames already on disk, ImageNet normalisation, DCT high-pass
frequency stream, frame-level AUC (plus video-level mean aggregation for
reference).

Read-only: builds the architecture from the training config, loads checkpoints,
writes a JSON summary. Changes nothing in the repo.

Usage (from the repo root):

    PYTHONPATH=src python docs/research/probes/eval_checkpoints_celebdf.py \
        --checkpoints checkpoints/rfam_core_focal_all/last.pth \
        --out outputs/celebdf_v2_sweep.json

    # whole family, glob patterns allowed
    PYTHONPATH=src python docs/research/probes/eval_checkpoints_celebdf.py \
        --checkpoints 'checkpoints/rfam_core_focal_all/epoch_*.pth' \
                      'checkpoints/rfam_core_focal_all/best_acc_0.938_auc_0.982.pth' \
                      'checkpoints/rfam_core_focal_all/last.pth' \
        --out outputs/celebdf_v2_sweep.json
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, "src")

import models.backbones  # noqa: F401  (registry side effects)
import models.fusion  # noqa: F401
from config import load_config
from datasets import CelebDFDataset
from frequency.dct import FrequencyCue
from train import _build_backbone, _build_detector, _build_fusion
from transforms.augmentations import get_augmentation, get_normalize

DEFAULT_ROOT = "/mnt/d/Datasets/Celeb-DF-v2-test-frames-full"


def eer_from_scores(labels, scores):
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/rfam_core_focal_gpu.yaml")
    p.add_argument("--frames-root", default=DEFAULT_ROOT)
    p.add_argument("--checkpoints", nargs="+", required=True,
                   help="paths or glob patterns")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-frames", type=int, default=0,
                   help="debug: score only the first N frames")
    p.add_argument("--out", default="outputs/celebdf_v2_sweep.json")
    p.add_argument("--save-scores", default=None,
                   help="directory to store per-frame scores for paired analysis")
    return p.parse_args()


def expand(patterns):
    out = []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        out.extend(hits if hits else [pat])
    seen, uniq = set(), []
    for p in out:
        if p not in seen and os.path.isfile(p):
            seen.add(p)
            uniq.append(p)
    return uniq


@torch.no_grad()
def score_model(model, loader, device, n_frames):
    model.eval()
    scores, labels = [], []
    done, t0 = 0, time.time()
    for rgb, freq, label in loader:
        rgb = rgb.to(device, non_blocking=True)
        freq = freq.to(device, non_blocking=True)
        logits = model(rgb, freq, doubled=False)["logits"]
        p_fake = torch.softmax(logits.float(), dim=1)[:, 1]
        scores.append(p_fake.cpu().numpy())
        labels.append(label.numpy())
        done += len(label)
        if done % (10 * len(label)) == 0:
            el = time.time() - t0
            print(f"    {done}/{n_frames} frames  ({done / el:.1f} fps)", flush=True)
    el = time.time() - t0
    return np.concatenate(scores), np.concatenate(labels).astype(int), el


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}")

    cfg = load_config(args.config)
    test_aug = get_augmentation(name="None", include_normalize=False)
    normalize = get_normalize(norm=cfg.augmentation.get("norm", "imagenet"))

    ds = CelebDFDataset(
        root=args.frames_root,
        split_json=None,
        transform=test_aug,
        freq_cue=FrequencyCue(alpha=0.33, mode="highpass"),
        normalize=normalize,
        mode=cfg.training_mode,
        quality=cfg.dataset.get("quality", "c23"),
        split="test",
    )
    paths = [p for p, _ in ds.imgs]
    labels_all = np.array([int(lab) for _, lab in ds.imgs])
    videos = [os.path.relpath(os.path.dirname(p), args.frames_root) for p in paths]

    if args.limit_frames:
        # Stratified-by-position sample so both classes appear (ds.imgs lists
        # all fake frames first, then all real frames).
        step = max(1, len(paths) // args.limit_frames)
        keep = np.arange(0, len(paths), step)[: args.limit_frames]
        ds.imgs = [ds.imgs[i] for i in keep]
        paths = [paths[i] for i in keep]
        labels_all = labels_all[keep]
        videos = [videos[i] for i in keep]

    n_frames = len(ds)
    n_real = int((labels_all == 0).sum())
    print(f"frames: {n_frames}  real: {n_real}  fake: {n_frames - n_real}  "
          f"videos: {len(set(videos))}")

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    ckpts = expand(args.checkpoints)
    print(f"checkpoints: {len(ckpts)}")
    results = []
    for path in ckpts:
        print(f"\n== {os.path.basename(path)}", flush=True)
        model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)
        ckpt = torch.load(path, map_location=device, weights_only=False)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"  WARNING missing={len(missing)} unexpected={len(unexpected)}")

        scores, labels, elapsed = score_model(model, loader, device, n_frames)
        frame_auc = float(roc_auc_score(labels, scores))
        frame_eer = eer_from_scores(labels, scores)

        # video-level: mean of frame scores per video
        vid = {}
        for v, s, y in zip(videos, scores, labels):
            vid.setdefault(v, [[], y])[0].append(float(s))
        vs = np.array([np.mean(c[0]) for c in vid.values()])
        vy = np.array([c[1] for c in vid.values()])
        video_auc = float(roc_auc_score(vy, vs))
        video_eer = eer_from_scores(vy, vs)

        rec = {
            "checkpoint": path,
            "frames": int(n_frames),
            "videos": int(len(vid)),
            "frame_auc": frame_auc,
            "frame_eer": frame_eer,
            "video_auc": video_auc,
            "video_eer": video_eer,
            "score_mean_real": float(scores[labels == 0].mean()),
            "score_mean_fake": float(scores[labels == 1].mean()),
            "seconds": round(elapsed, 1),
            "frames_per_sec": round(n_frames / max(elapsed, 1e-9), 1),
        }
        results.append(rec)
        print(f"  frame AUC {frame_auc:.4f}  EER {frame_eer * 100:.2f}%  "
              f"| video AUC {video_auc:.4f}  EER {video_eer * 100:.2f}%  "
              f"| {rec['frames_per_sec']} fps", flush=True)

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"protocol": "CORE frame-level, Celeb-DF v2 test, 3 fps, full",
                       "config": args.config,
                       "frames_root": args.frames_root,
                       "results": results}, f, indent=2)

        if args.save_scores:
            os.makedirs(args.save_scores, exist_ok=True)
            tag = os.path.splitext(os.path.basename(path))[0]
            np.savez(os.path.join(args.save_scores, f"{tag}.npz"),
                     scores=scores, labels=labels,
                     videos=np.array(videos))

    print(f"\nwrote {args.out}")
    if len(results) > 1:
        print("\ncheckpoint                                      frame AUC   EER%   video AUC")
        for r in sorted(results, key=lambda r: -r["frame_auc"]):
            print(f"{os.path.basename(r['checkpoint']):45s} {r['frame_auc']:.4f}   "
                  f"{r['frame_eer'] * 100:5.2f}    {r['video_auc']:.4f}")


if __name__ == "__main__":
    main()
