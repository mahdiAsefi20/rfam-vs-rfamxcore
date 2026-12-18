"""Inspect the RFAM attention gates of a trained checkpoint.

If a level's gates are near zero the level's features are gated away, which would
explain both a dead consistency term on `high` and its tiny feature norm.
Read-only probe; no repo changes.

Run from the repo root:

    PYTHONPATH=src python docs/research/probes/probe_attention_gates.py \
        --checkpoint checkpoints/rfam_core_full/last.pth \
        --config configs/rfam_core_full.yaml
"""

import argparse, sys, random

import numpy as np
import torch

sys.path.insert(0, "src")

import models.backbones  # noqa: F401
import models.fusion  # noqa: F401
from config import load_config
from datasets import FFppDataset
from frequency.dct import FrequencyCue
from train import _build_backbone, _build_detector, _build_fusion
from transforms.augmentations import get_augmentation, get_normalize

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/rfam_core_focal_gpu.yaml")
ap.add_argument("--checkpoint", default="checkpoints/rfam_core_focal_all/last.pth")
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

cfg = load_config(args.config)
device = torch.device("cuda")
model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)
ck = torch.load(args.checkpoint, map_location=device,
                weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
print("ckpt:", args.checkpoint, "epoch0based:", ck.get("epoch"))

captured = {}
for level in ("low", "mid", "high"):
    mod = getattr(model, f"rfam_{level}")
    def wrap(mod, level):
        orig = mod.forward
        def f(*a, **kw):
            out = orig(*a, **kw)
            captured[level] = out
            return out
        return f
    mod.forward = wrap(mod, level)

ds = FFppDataset(
    root=cfg.dataset.root, split_json=cfg.dataset.split_json,
    transform=get_augmentation(name="None", include_normalize=False),
    freq_cue=FrequencyCue(alpha=0.33, mode="highpass"),
    normalize=get_normalize(norm="imagenet"),
    mode=cfg.training_mode, quality=cfg.dataset.get("quality", "c23"),
    manipulation=cfg.dataset.get("manipulation", "all"), split="test",
)
rng = random.Random(args.seed)
batch = [ds[rng.randrange(len(ds))] for _ in range(args.samples)]
rgb = torch.stack([b[0] for b in batch]).to(device)
freq = torch.stack([b[1] for b in batch]).to(device)
label = np.array([b[2] for b in batch]).astype(int)

with torch.no_grad():
    out = model(rgb, freq, doubled=False)

print(f"n={len(batch)}  real={int((label == 0).sum())}  fake={int((label == 1).sum())}\n")
print(f"{'level':6s} {'map':4s} {'mean':>7s} {'p05':>7s} {'p50':>7s} {'p95':>7s} "
      f"{'max':>7s} {'frac<0.05':>10s}  (spatial shape)")
for level in ("low", "mid", "high"):
    a1, a2 = captured[level]
    for name, a in (("A1", a1), ("A2", a2)):
        v = a.detach().float().cpu().numpy().ravel()
        print(f"{level:6s} {name:4s} {v.mean():7.4f} {np.percentile(v, 5):7.4f} "
              f"{np.percentile(v, 50):7.4f} {np.percentile(v, 95):7.4f} {v.max():7.4f} "
              f"{np.mean(v < 0.05):10.3f}  {tuple(a.shape[2:])}")

with torch.no_grad():
    streams = model._process_dual_stream(rgb, freq)
    lv = model.fusion.compute_levels(streams)
    full = model.fusion.compute(streams)
print()
for k in ("low", "mid", "high"):
    print(f"pooled {k:5s} norm {lv[k].norm(dim=1).mean():7.3f}  "
          f"share of full-vector squared norm: {(lv[k].norm(dim=1)**2).mean() / (full.norm(dim=1)**2).mean() * 100:5.1f}%")
print(f"logits logit(fake)-logit(real) mean  real={ (out['logits'][label==0,1]-out['logits'][label==0,0]).mean():.3f}"
      f"  fake={ (out['logits'][label==1,1]-out['logits'][label==1,0]).mean():.3f}")
