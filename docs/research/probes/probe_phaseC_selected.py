"""Phase C probe: attention gates, per-level view cosine, effective rank.

Read-only measurement on a trained rfam_core checkpoint. Answers roadmap gate
G1 (is the frequency branch gated alive?) and G2 (does the mid/high feature
space collapse?), and reports the real magnitude of the consistency signal.

Run from the repo root:

    PYTHONPATH=src python docs/research/probes/probe_phaseC_selected.py \
        --checkpoint checkpoints/freq_all_12/best_acc_0.958_auc_0.989.pth \
        --config configs/rfam_core_freq_ema.yaml \
        --out outputs/probe_phaseC_sel13.json
"""

import argparse
import json
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")

from omegaconf import OmegaConf

import models.backbones  # noqa: F401
import models.fusion  # noqa: F401
from config import load_config
from datasets import FFppDataset
from frequency.dct import FrequencyCue
from train import _build_backbone, _build_detector, _build_fusion
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform

LEVELS = ("low", "mid", "high")


def _stats(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    return {
        "mean": float(v.mean()),
        "p05": float(np.percentile(v, 5)),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
        "frac_below_0.05": float(np.mean(v < 0.05)),
    }


def _effective_rank(feat):
    """Participation ratio of the feature covariance spectrum."""
    x = feat.double()
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.shape[0] - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s1 = eig.sum()
    s2 = (eig**2).sum()
    return {
        "participation_ratio": float((s1**2 / s2).item()) if s2 > 0 else 0.0,
        "dim": int(feat.shape[1]),
        "n": int(feat.shape[0]),
        "mean_per_dim_variance": float(eig.mean().item()),
        "top1_share": float(eig[-1].item() / s1.item()) if s1 > 0 else 0.0,
    }


def _cos_stats(a, b):
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    cos = (a * b).sum(dim=1)
    return {
        "mean_cos": float(cos.mean().item()),
        "min_cos": float(cos.min().item()),
        "loss_1mcos_sq": float(((1.0 - cos) ** 2).mean().item()),
        "frac_cos_above_0.99": float((cos > 0.99).float().mean().item()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="YAML config; omit to rebuild from the checkpoint's stored config")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-init", action="store_true",
                    help="control: same architecture, untrained weights")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = OmegaConf.create(ck["config"])

    model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)
    if args.random_init:
        model.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        model.eval()
        print("CONTROL: random init, checkpoint weights NOT loaded")
    else:
        model.load_state_dict(ck["model"])
        model.eval()
        print(f"ckpt epoch={ck.get('epoch')} val_auc={ck.get('val_auc')}")

    captured = {}
    for level in LEVELS:
        mod = getattr(model, f"rfam_{level}")
        orig = mod.forward

        def wrapped(*a, _orig=orig, _level=level, **kw):
            out = _orig(*a, **kw)
            captured[_level] = (out[0].detach(), out[1].detach())
            return out

        mod.forward = wrapped

    clean = get_augmentation(name="None", include_normalize=False)
    norm = get_normalize(norm=cfg.augmentation.get("norm", "imagenet"))
    freq_cfg = cfg.get("frequency", {}) or {}
    cue = FrequencyCue(alpha=freq_cfg.get("alpha", 0.33),
                       mode=freq_cfg.get("mode", "highpass"))
    common = dict(
        root=cfg.dataset.root,
        split_json=cfg.dataset.val_split_json,
        freq_cue=cue,
        normalize=norm,
        mode=cfg.training_mode,
        quality=cfg.dataset.get("quality", "c23"),
        manipulation=cfg.dataset.get("manipulation", "all"),
        split="train",
    )
    ds_clean = FFppDataset(transform=clean, **common)
    ds_pair = FFppDataset(transform=TwoTransform(
        get_augmentation(name="DFDC_selim", include_normalize=False)), **common)

    labels = np.array([int(lbl) for _, lbl in ds_clean.imgs])
    rng = random.Random(args.seed)
    n_each = args.frames // 2
    real_idx = rng.sample(np.flatnonzero(labels == 0).tolist(), n_each)
    fake_idx = rng.sample(np.flatnonzero(labels == 1).tolist(), n_each)
    idx = real_idx + fake_idx

    batch = [ds_clean[i] for i in idx]
    rgb = torch.stack([b[0] for b in batch]).to(device)
    freq = torch.stack([b[1] for b in batch]).to(device)
    y = np.array([int(b[2]) for b in batch])

    with torch.no_grad():
        out = model(rgb, freq, doubled=False)
        logits = out["logits"]
        margin = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
        streams = model._process_dual_stream(rgb, freq)
        levels = model.fusion.compute_levels(streams)
        full = model.fusion.compute(streams)
        feat_mid = levels["mid"].detach().float().cpu()
        feat_high = levels["high"].detach().float().cpu()

    gate_report = {}
    for level in LEVELS:
        a1, a2 = captured[level]
        gate_report[level] = {
            "rgb_view_A1": _stats(a1.float().cpu().numpy()),
            "freq_view_A2": _stats(a2.float().cpu().numpy()),
        }

    pooled = {}
    for k in LEVELS:
        v = levels[k].detach().float()
        pooled[k] = {
            "mean_norm": float(v.norm(dim=1).mean().item()),
            "share_of_full_sq_norm_pct": float(
                (v.norm(dim=1) ** 2).mean().item()
                / max(1e-12, (full.norm(dim=1) ** 2).mean().item()) * 100.0
            ),
        }

    pair_batch = [ds_pair[i] for i in idx]
    rgb1 = torch.stack([b[0][0] for b in pair_batch]).to(device)
    rgb2 = torch.stack([b[0][1] for b in pair_batch]).to(device)
    f1 = torch.stack([b[1][0] for b in pair_batch]).to(device)
    f2 = torch.stack([b[1][1] for b in pair_batch]).to(device)

    with torch.no_grad():
        paired = model(torch.cat([rgb1, rgb2], dim=0),
                       torch.cat([f1, f2], dim=0), doubled=True)

    cosine = {}
    for key, name in (("feat_mid", "mid"), ("feat_high", "high"), ("feat", "full")):
        if f"{key}_v1" not in paired:
            continue
        cosine[name] = _cos_stats(paired[f"{key}_v1"].float(), paired[f"{key}_v2"].float())

    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch_index": int(ck.get("epoch", -1)),
        "checkpoint_val_auc": ck.get("val_auc"),
        "config": args.config,
        "n_frames": int(len(idx)),
        "n_real": int((y == 0).sum()),
        "n_fake": int((y == 1).sum()),
        "gates": gate_report,
        "pooled_levels": pooled,
        "effective_rank": {
            "mid": _effective_rank(feat_mid),
            "high": _effective_rank(feat_high),
        },
        "view_pair_cosine": cosine,
        "logit_margin": {
            "real_mean": float(margin[y == 0].mean()),
            "fake_mean": float(margin[y == 1].mean()),
        },
    }

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print("\n== gates (mean) ==")
    for level in LEVELS:
        g = gate_report[level]
        print(f"{level:5s} A1(rgb)={g['rgb_view_A1']['mean']:.4f} "
              f"A2(freq)={g['freq_view_A2']['mean']:.4f} "
              f"frac<0.05 A1={g['rgb_view_A1']['frac_below_0.05']:.3f} "
              f"A2={g['freq_view_A2']['frac_below_0.05']:.3f}")
    print("\n== pooled levels ==")
    for k in LEVELS:
        print(f"{k:5s} norm={pooled[k]['mean_norm']:.3f} share={pooled[k]['share_of_full_sq_norm_pct']:.1f}%")
    print("\n== effective rank ==")
    for k in ("mid", "high"):
        e = report["effective_rank"][k]
        print(f"{k:5s} PR={e['participation_ratio']:.1f}/{e['dim']} "
              f"mean_var={e['mean_per_dim_variance']:.4f} top1={e['top1_share']:.3f}")
    print("\n== view-pair cosine ==")
    for k, v in cosine.items():
        print(f"{k:5s} mean_cos={v['mean_cos']:.6f} loss={(1 - v['mean_cos']) ** 2:.2e} "
              f"frac>0.99={v['frac_cos_above_0.99']:.3f}")
    print(f"\nlogit margin real={report['logit_margin']['real_mean']:.3f} "
          f"fake={report['logit_margin']['fake_mean']:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
