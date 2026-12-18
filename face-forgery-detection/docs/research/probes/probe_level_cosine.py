"""Measure view-pair cosine similarity per feature level for a trained
rfam_core checkpoint. Research probe only -- no repo changes.

Usage (from the repo root):

    PYTHONPATH=src python docs/research/probes/probe_level_cosine.py \
        --checkpoint checkpoints/rfam_core_full/last.pth \
        --config configs/rfam_core_full.yaml
"""

import argparse, sys, random
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")

import models.backbones  # noqa: F401
import models.fusion  # noqa: F401
from omegaconf import OmegaConf
from config import load_config
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform
from datasets import FFppDataset
from frequency.dct import FrequencyCue
from models.detector import Detector
from registry import BACKBONES, FUSIONS
from train import _build_backbone, _build_fusion, _build_detector

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/rfam_core_focal_gpu.yaml")
ap.add_argument("--checkpoint", default="checkpoints/rfam_core_focal_all/last.pth")
ap.add_argument("--frames", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

cfg = load_config(args.config)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)
ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
state = ckpt.get("model", ckpt.get("state_dict", ckpt))
missing, unexpected = model.load_state_dict(state, strict=False)
print("ckpt:", args.checkpoint, "epoch0based:", ckpt.get("epoch"),
      "missing:", len(missing), "unexpected:", len(unexpected))
model.eval()

norm = get_normalize(norm=cfg.augmentation.get("norm", "imagenet"))
freq_norm = get_normalize(norm=cfg.augmentation.get("freq_norm", "imagenet"))
aug = TwoTransform(get_augmentation(name="DFDC_selim", include_normalize=False))
clean_aug = get_augmentation(name="None", include_normalize=False)
cue = FrequencyCue(alpha=0.33, mode="highpass")

ds = FFppDataset(
    root=cfg.dataset.root,
    split_json=cfg.dataset.split_json,
    transform=aug,
    freq_cue=cue,
    normalize=norm,
    freq_normalize=freq_norm,
    mode=cfg.training_mode,
    quality=cfg.dataset.get("quality", "c23"),
    manipulation=cfg.dataset.get("manipulation", "all"),
    split="train",
)
print("dataset len:", len(ds))

rng = random.Random(0)
idxs = [rng.randrange(len(ds)) for _ in range(args.frames)]

# two independent augmented views
batches = [ds[i] for i in idxs]
rgb = torch.stack([b[0][0] for b in batches]).to(device)
rgb2 = torch.stack([b[0][1] for b in batches]).to(device)
freq = torch.stack([b[1][0] for b in batches]).to(device)
freq2 = torch.stack([b[1][1] for b in batches]).to(device)
print("view pixel L1 diff (mean):", (rgb - rgb2).abs().mean().item())
print("view pixel max diff:", (rgb - rgb2).abs().max().item())


@torch.no_grad()
def feats(rgb, freq):
    streams = model._process_dual_stream(rgb, freq)
    full = model.fusion.compute(streams)
    lv = model.fusion.compute_levels(streams)
    return {"full": full, "low": lv["low"], "mid": lv["mid"], "high": lv["high"]}


@torch.no_grad()
def report(tag, a, b):
    for k in ("full", "low", "mid", "high"):
        x = F.normalize(a[k], dim=1)
        y = F.normalize(b[k], dim=1)
        cos = (x * y).sum(1)
        loss = ((1 - cos) ** 2).mean().item()
        print(f"  {tag:8s} {k:5s} cos mean={cos.mean():.5f} min={cos.min():.5f} "
              f"max={cos.max():.5f}  consistency_loss=((1-cos)^2).mean={loss:.6f}"
              f"  featnorm={a[k].norm(dim=1).mean():.2f}")


A = feats(rgb, freq)
B = feats(rgb2, freq2)
report("aug-aug", A, B)
