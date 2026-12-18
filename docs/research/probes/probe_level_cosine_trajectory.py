"""Consistency-loss magnitude vs. feature level, across checkpoints.
Mirrors the training batch exactly: [view1 ; view2] concatenation.
Research probe only -- no repo changes."""

import sys, random
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")

import models.backbones  # noqa: F401
import models.fusion  # noqa: F401
from config import load_config
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform
from datasets import FFppDataset
from frequency.dct import FrequencyCue
from train import _build_backbone, _build_fusion, _build_detector

cfg = load_config("configs/rfam_core_focal_gpu.yaml")
device = torch.device("cuda")
model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)

norm = get_normalize(norm="imagenet")
freq_norm = get_normalize(norm="imagenet")
aug = TwoTransform(get_augmentation(name="DFDC_selim", include_normalize=False))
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
rng = random.Random(0)
idxs = [rng.randrange(len(ds)) for _ in range(24)]
batches = [ds[i] for i in idxs]
rgb = torch.stack([b[0][0] for b in batches]).to(device)
rgb2 = torch.stack([b[0][1] for b in batches]).to(device)
freq = torch.stack([b[1][0] for b in batches]).to(device)
freq2 = torch.stack([b[1][1] for b in batches]).to(device)
label = torch.tensor([b[2] for b in batches]).to(device).long()

rgb_d = torch.cat([rgb, rgb2], 0)
freq_d = torch.cat([freq, freq2], 0)
label_d = torch.cat([label, label], 0)


@torch.no_grad()
def cos_loss(a, b):
    x = F.normalize(a, dim=1)
    y = F.normalize(b, dim=1)
    return ((1.0 - (x * y).sum(1)) ** 2).mean().item()


for name in ("epoch_4_acc_0.927_auc_0.970.pth", "epoch_14_acc_0.924_auc_0.973.pth",
             "last.pth"):
    ck = torch.load(f"checkpoints/rfam_core_focal_all/{name}", map_location=device,
                    weights_only=False)
    model.load_state_dict(ck.get("model", ck.get("state_dict", ck)))
    model.eval()
    with torch.no_grad():
        o = model(rgb_d, freq_d, doubled=True)
        logits = o["logits"]
        focal = F.cross_entropy(logits, label_d, reduction="mean")
        ce = F.cross_entropy(logits, label_d, reduction="mean")
        p = torch.softmax(logits, 1)[:, 1]
        focal_g2 = (-(1 - p) ** 2 * torch.log(p.clamp_min(1e-8)) * (label_d == 1)
                    - p ** 2 * torch.log((1 - p).clamp_min(1e-8)) * (label_d == 0))
        focal_g2 = (focal_g2 * ((label_d == 1) | (label_d == 0))).mean().item()
    print(f"\n{name}")
    print(f"  CE={ce.item():.4f}  focal(gamma=2)={focal_g2:.4f}")
    parts = {}
    for k, suffix in (("full", "feat"), ("mid", "feat_mid"), ("high", "feat_high")):
        l = cos_loss(o[f"{suffix}_v1"], o[f"{suffix}_v2"])
        parts[k] = l
        print(f"  {k:5s} cos-loss={l:.3e}   alpha=2 -> {2*l:.3e}"
              f"   (x{focal_g2 and 2*l/focal_g2:.3f} focal)")
    print(f"  alpha on 'high' needed to equal alpha=2 on 'full': "
          f"{2*parts['full']/parts['high'] if parts['high'] else float('inf'):,.0f}")
