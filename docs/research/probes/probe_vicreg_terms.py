"""Measure the VICReg terms on a trained checkpoint's real feature pairs.

The covariance term is estimated from a batch of 2 x 10 = 20 samples over a
128-d projection, which is a small-sample regime: even pure noise has an
expected covariance term of ``(proj_dim - 1) / (n - 1)`` because the sample
correlation matrix is rank-limited. This probe reports the measured terms next
to that floor so "the covariance term is noise" can be checked, not assumed.

Run from the repo root:

    PYTHONPATH=src /home/mahdi/miniconda3/envs/rfam/bin/python \
        docs/research/probes/probe_vicreg_terms.py \
        --checkpoint checkpoints/freq_all_12/best_acc_0.958_auc_0.989.pth \
        --config configs/rfam_core_freq_ema.yaml \
        --frames 10 \
        --out outputs/probe_vicreg_terms.json
"""

import argparse
import json
import sys

import torch

sys.path.insert(0, "src")

import models.backbones  # noqa: F401
import models.fusion  # noqa: F401
from config import load_config
from datasets import FFppDataset
from frequency.dct import FrequencyCue
from losses.consistency import ConsistencyVICRegLoss
from train import _build_backbone, _build_detector, _build_fusion
from transforms.augmentations import get_augmentation, get_normalize
from transforms.two_transform import TwoTransform

LEVELS = (("feat_mid", "mid"), ("feat_high", "high"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--frames", type=int, default=10,
                    help="pair count; the loss sees 2x this many samples")
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--cov-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _build_detector(cfg, _build_backbone(cfg), _build_fusion(cfg)).to(device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()

    cue = FrequencyCue(alpha=cfg.frequency.get("alpha", 0.33),
                       mode=cfg.frequency.get("mode", "highpass"))
    norm = get_normalize(norm=cfg.augmentation.get("norm", "imagenet"))
    ds = FFppDataset(
        root=cfg.dataset.root,
        split_json=cfg.dataset.val_split_json,
        transform=TwoTransform(get_augmentation(name="DFDC_selim", include_normalize=False)),
        freq_cue=cue,
        normalize=norm,
        mode=cfg.training_mode,
        quality=cfg.dataset.get("quality", "c23"),
        manipulation=cfg.dataset.get("manipulation", "all"),
        split="train",
    )
    batch = [ds[i] for i in range(args.frames)]
    rgb = torch.stack([b[0][0] for b in batch] + [b[0][1] for b in batch]).to(device)
    freq = torch.stack([b[1][0] for b in batch] + [b[1][1] for b in batch]).to(device)

    with torch.no_grad():
        out = model(rgb, freq, doubled=True)

    report = {
        "checkpoint": args.checkpoint,
        "epoch_index": int(ck.get("epoch", -1)),
        "n_pairs": args.frames,
        "n_samples": 2 * args.frames,
        "proj_dim": args.proj_dim,
        "levels": {},
    }
    n = 2 * args.frames
    floor_mean_r2 = 1.0 / max(1, n - 1)
    floor_sum_over_dim = (args.proj_dim - 1) * floor_mean_r2

    for key, name in LEVELS:
        v1 = out[f"{key}_v1"]
        v2 = out[f"{key}_v2"]
        cos = torch.nn.functional.cosine_similarity(v1, v2, dim=1)
        loss_fn = ConsistencyVICRegLoss(proj_dim=args.proj_dim, seed=args.seed)
        x1 = v1.clone().requires_grad_(True)
        x2 = v2.clone().requires_grad_(True)
        total = loss_fn(x1, x2)
        terms = {k: float(v.item()) for k, v in loss_fn.last_terms.items()}
        total.backward()
        weight = args.cov_weight
        sum_over_dim = terms["cov_raw"] * max(1, args.proj_dim - 1)
        report["levels"][name] = {
            "view_cosine_mean": float(cos.mean().item()),
            "view_cosine_min": float(cos.min().item()),
            "feature_dim": int(v1.shape[1]),
            "feature_norm_mean": float(v1.norm(dim=1).mean().item()),
            **terms,
            "total": float(total.item()),
            "grad_norm_v1": float(x1.grad.norm().item()),
            "grad_norm_v2": float(x2.grad.norm().item()),
            "cov_raw_mean_sq_corr": terms["cov_raw"],
            "cov_sum_over_dim": sum_over_dim,
            "noise_floor_mean_r2": floor_mean_r2,
            "noise_floor_sum_over_dim": floor_sum_over_dim,
            "cov_over_floor": terms["cov_raw"] / floor_mean_r2 if floor_mean_r2 else None,
            "contribution": {
                "inv": terms["inv"],
                "var": terms["var"],
                "cov_weighted": weight * terms["cov"],
            },
        }

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"n_samples={n} proj_dim={args.proj_dim} "
          f"mean-r2 floor={floor_mean_r2:.4f} (sum/d floor={floor_sum_over_dim:.2f})")
    for name, r in report["levels"].items():
        print(f"\n{name}: cos={r['view_cosine_mean']:.4f} norm={r['feature_norm_mean']:.2f}")
        print(f"  inv={r['inv']:.4f} var={r['var']:.4f} cov={r['cov']:.3f} "
              f"(raw {r['cov_raw_mean_sq_corr']:.3f}, {r['cov_over_floor']:.1f}x floor)")
        print(f"  legacy sum/d value {r['cov_sum_over_dim']:.2f}")
        print(f"  weighted contributions: inv={r['contribution']['inv']:.3f} "
              f"var={r['contribution']['var']:.3f} "
              f"cov={r['contribution']['cov_weighted']:.3f}")
        print(f"  grad norms: {r['grad_norm_v1']:.2f} / {r['grad_norm_v2']:.2f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
