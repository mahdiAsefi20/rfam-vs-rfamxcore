"""
Diagnostic script to find why the model is biased toward predicting 'fake'.
Checks: label encoding, loss magnitudes, per-class softmax, feature collapse, gradient flow.

Usage:
    PYTHONPATH=src python diagnose.py --checkpoint checkpoints/best_acc_0.868_auc_0.934.pth \
        --data-root /mnt/d/Dataset/FF_nys_prep_with_mask \
        --split-json /mnt/d/Dataset/FF_nys_prep_with_mask/split/val.json \
        --device cuda
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F


def softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--split-json", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-batches", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # =====================================================================
    # CHECK 1: Load checkpoint and verify label/weight alignment
    # =====================================================================
    print("=" * 70)
    print("CHECK 1: Label/Weight Alignment")
    print("=" * 70)

    from losses.focal import FocalLoss
    focal = FocalLoss(gamma=2.0, real_weight=4.0, fake_weight=1.0)
    print(f"  Focal config: real_weight={focal.real_weight}, fake_weight={focal.fake_weight}")
    print(f"  Weight tensor would be: [{focal.real_weight}, {focal.fake_weight}]")
    print(f"  weight[0] (applied to label=0) = {focal.real_weight}")
    print(f"  weight[1] (applied to label=1) = {focal.fake_weight}")

    from inference import Inferencer
    inferencer = Inferencer(args.checkpoint, device=str(device))
    print(f"  Training mode: {inferencer.training_mode}")

    # Check what the dataset assigns as labels
    from frequency.dct import FrequencyCue
    from transforms.augmentations import get_augmentation, get_normalize
    from transforms.two_transform import TwoTransform

    freq_cue = FrequencyCue(alpha=0.33, mode="highpass")
    train_aug = get_augmentation(name="DFDC_selim", image_size=299, include_normalize=False)
    normalize = get_normalize(norm="imagenet")
    train_transform = TwoTransform(train_aug)

    from datasets.ff import FFppDataset
    dataset = FFppDataset(
        root=args.data_root,
        split_json=args.split_json,
        transform=train_transform,
        freq_cue=freq_cue,
        normalize=normalize,
        mode=inferencer.training_mode,
        manipulation="all",
    )

    # Count labels in dataset
    labels = [label for _, label in dataset.imgs]
    n_real = labels.count(0)
    n_fake = labels.count(1)
    print(f"\n  Dataset labels: real(label=0)={n_real}, fake(label=1)={n_fake}")
    print(f"  Label 0 = {'REAL' if n_real < n_fake else 'FAKE'}")
    print(f"  Label 1 = {'FAKE' if n_fake > n_real else 'REAL'}")
    print(f"  => weight[0]={focal.real_weight:.1f} applied to {'REAL' if n_real < n_fake else 'FAKE'}")
    print(f"  => weight[1]={focal.fake_weight:.1f} applied to {'FAKE' if n_fake > n_real else 'REAL'}")

    # =====================================================================
    # CHECK 2: Load a batch and verify label distribution
    # =====================================================================
    print("\n" + "=" * 70)
    print("CHECK 2: Batch Label Distribution")
    print("=" * 70)

    from torch.utils.data import DataLoader
    from trainer.common import StratifiedBatchSampler

    all_labels = [int(l) for _, l in dataset.imgs]
    sampler = StratifiedBatchSampler(all_labels, batch_size=8)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    batch = next(iter(loader))
    rgb, freq, label = batch
    if isinstance(rgb, (list, tuple)):
        rgb_cat = torch.cat(rgb, dim=0)
        freq_cat = torch.cat(freq, dim=0)
        label_cat = torch.cat([label, label], dim=0)
    else:
        rgb_cat = rgb
        freq_cat = freq
        label_cat = label

    print(f"  Original batch labels: {label.tolist()}")
    print(f"  After TwoTransform+cat: {label_cat.tolist()}")
    print(f"  Label 0 (real) count: {(label_cat == 0).sum().item()}")
    print(f"  Label 1 (fake) count: {(label_cat == 1).sum().item()}")
    print(f"  rgb shape: {rgb_cat.shape}")
    print(f"  freq shape: {freq_cat.shape}")

    # =====================================================================
    # CHECK 3: Forward pass — per-class softmax, loss magnitudes, features
    # =====================================================================
    print("\n" + "=" * 70)
    print("CHECK 3: Model Output Analysis (per-batch)")
    print("=" * 70)

    inferencer.model.eval()
    all_p_fake_real = []
    all_p_fake_fake = []
    all_feat_v1 = []
    all_feat_v2 = []

    for i, batch in enumerate(loader):
        if i >= args.num_batches:
            break

        rgb, freq, label = batch
        if isinstance(rgb, (list, tuple)):
            rgb_cat = torch.cat(rgb, dim=0).to(device)
            freq_cat = torch.cat(freq, dim=0).to(device)
            label_cat = torch.cat([label, label], dim=0).to(device).long()
        else:
            rgb_cat = rgb.to(device)
            freq_cat = freq.to(device)
            label_cat = label.to(device).long()

        with torch.no_grad():
            model_out = inferencer.model(rgb_cat, freq_cat)

        logits = model_out["logits"].cpu().numpy()
        probs = softmax(logits)
        label_np = label_cat.cpu().numpy()

        real_mask = label_np == 0
        fake_mask = label_np == 1

        p_fake = probs[:, 1]

        mean_p_fake_real = p_fake[real_mask].mean() if real_mask.any() else float("nan")
        mean_p_fake_fake = p_fake[fake_mask].mean() if fake_mask.any() else float("nan")

        all_p_fake_real.append(mean_p_fake_real)
        all_p_fake_fake.append(mean_p_fake_fake)

        # Feature stats
        if "feat_v1" in model_out and "feat_v2" in model_out:
            fv1 = model_out["feat_v1"].cpu()
            fv2 = model_out["feat_v2"].cpu()
            all_feat_v1.append(fv1)
            all_feat_v2.append(fv2)

        print(f"  Batch {i}: P(fake|real)={mean_p_fake_real:.4f}  P(fake|fake)={mean_p_fake_fake:.4f}  "
              f"gap={mean_p_fake_fake - mean_p_fake_real:.4f}")

    # =====================================================================
    # CHECK 4: Feature collapse analysis
    # =====================================================================
    print("\n" + "=" * 70)
    print("CHECK 4: Feature Collapse Analysis")
    print("=" * 70)

    if all_feat_v1:
        feat_v1_all = torch.cat(all_feat_v1, dim=0)
        feat_v2_all = torch.cat(all_feat_v2, dim=0)

        # Feature variance (across samples, per dimension)
        feat_var = feat_v1_all.var(dim=0).mean().item()
        feat_std = feat_v1_all.std(dim=0).mean().item()
        print(f"  feat_v1 per-dim mean std: {feat_std:.6f}")
        print(f"  feat_v1 per-dim mean var: {feat_var:.6f}")

        # Cosine similarity between v1 and v2
        fv1_norm = F.normalize(feat_v1_all, dim=1)
        fv2_norm = F.normalize(feat_v2_all, dim=1)
        cos_sim = (fv1_norm * fv2_norm).sum(dim=1)
        print(f"  cosine_sim(feat_v1, feat_v2): mean={cos_sim.mean():.4f}  std={cos_sim.std():.4f}")

        # Feature norm
        feat_norm = feat_v1_all.norm(dim=1)
        print(f"  feat_v1 L2 norm: mean={feat_norm.mean():.4f}  std={feat_norm.std():.4f}")

        # Inter-sample cosine similarity (are all samples mapped to similar features?)
        n = min(feat_v1_all.shape[0], 64)
        subset = feat_v1_all[:n]
        subset_norm = F.normalize(subset, dim=1)
        inter_cosine = torch.mm(subset_norm, subset_norm.T)
        # Mask out diagonal
        mask = ~torch.eye(n, dtype=torch.bool)
        inter_mean = inter_cosine[mask].mean().item()
        print(f"  inter-sample cosine similarity (n={n}): mean={inter_mean:.4f}")
        if inter_mean > 0.95:
            print("  WARNING: Features are nearly identical across samples — COLLAPSE DETECTED")
        elif inter_mean > 0.8:
            print("  WARNING: Features are very similar across samples — possible partial collapse")
        else:
            print("  OK: Features are reasonably diverse across samples")
    else:
        print("  No features available (model not in rfam_core mode?)")

    # =====================================================================
    # CHECK 5: Loss magnitude analysis
    # =====================================================================
    print("\n" + "=" * 70)
    print("CHECK 5: Loss Magnitude Analysis")
    print("=" * 70)

    inferencer.model.train()
    from losses.composite import LossComposite
    from omegaconf import OmegaConf

    loss_configs = [
        {"name": "focal", "weight": 1.0, "gamma": 2.0, "real_weight": 4.0, "fake_weight": 1.0},
        {"name": "consistency_cos", "weight": 2.0},
    ]
    # Need to copy configs since LossComposite pops from them
    import copy
    loss_configs_copy = copy.deepcopy(loss_configs)
    loss_composite = LossComposite(loss_configs_copy)

    for i, batch in enumerate(loader):
        if i >= args.num_batches:
            break

        rgb, freq, label = batch
        if isinstance(rgb, (list, tuple)):
            rgb_cat = torch.cat(rgb, dim=0).to(device)
            freq_cat = torch.cat(freq, dim=0).to(device)
            label_cat = torch.cat([label, label], dim=0).to(device).long()
        else:
            rgb_cat = rgb.to(device)
            freq_cat = freq.to(device)
            label_cat = label.to(device).long()

        rgb_cat.requires_grad_(True)
        freq_cat.requires_grad_(True)

        model_out = inferencer.model(rgb_cat, freq_cat)
        total_loss, loss_dict = loss_composite(model_out, label_cat)

        # Compute gradients for each loss component
        print(f"  Batch {i}: total={total_loss.item():.4f}", end="")
        for name, val in loss_dict.items():
            print(f"  {name}={val.item():.4f} (weighted={loss_composite.loss_weights[name] * val.item():.4f})", end="")

        # Gradient magnitudes
        total_loss.backward(retain_graph=True)
        rgb_grad_norm = rgb_cat.grad.norm().item() if rgb_cat.grad is not None else 0
        print(f"  grad_norm(rgb)={rgb_grad_norm:.4f}")
        inferencer.model.zero_grad()

    inferencer.model.eval()

    # =====================================================================
    # CHECK 6: Single-sample trace (real vs fake)
    # =====================================================================
    print("\n" + "=" * 70)
    print("CHECK 6: Single-Sample Trace (real vs fake)")
    print("=" * 70)

    # Find one real and one fake sample
    real_idx = next(i for i, (_, l) in enumerate(dataset.imgs) if l == 0)
    fake_idx = next(i for i, (_, l) in enumerate(dataset.imgs) if l == 1)

    for name, idx in [("REAL", real_idx), ("FAKE", fake_idx)]:
        rgb, freq, label = dataset[idx]
        if isinstance(rgb, (list, tuple)):
            rgb_t = torch.stack(rgb).to(device)
            freq_t = torch.stack(freq).to(device)
        else:
            rgb_t = rgb.unsqueeze(0).to(device)
            freq_t = freq.unsqueeze(0).to(device)

        with torch.no_grad():
            out = inferencer.model(rgb_t, freq_t)

        logits = out["logits"].cpu().numpy()[0]
        probs = softmax(logits.reshape(1, -1))[0]
        print(f"  {name} (label={label[0] if isinstance(label, (list, tuple)) else label}): "
              f"logits=[{logits[0]:.4f}, {logits[1]:.4f}]  "
              f"P(real)={probs[0]:.4f}  P(fake)={probs[1]:.4f}  "
              f"pred={'FAKE' if probs[1] > 0.5 else 'REAL'}")

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    avg_p_fake_real = np.mean(all_p_fake_real)
    avg_p_fake_fake = np.mean(all_p_fake_fake)
    print(f"  Average P(fake|real) = {avg_p_fake_real:.4f}")
    print(f"  Average P(fake|fake) = {avg_p_fake_fake:.4f}")
    print(f"  Discriminative gap   = {avg_p_fake_fake - avg_p_fake_real:.4f}")

    if avg_p_fake_real > 0.7 and avg_p_fake_fake > 0.7:
        print("\n  DIAGNOSIS: FEATURE COLLAPSE — model predicts fake for everything")
        print("  Root cause: consistency loss (weight=2.0) dominates over focal (weight=1.0)")
        print("  Fix: reduce consistency_cos weight to 0.0-0.1")
    elif avg_p_fake_real > 0.6 and avg_p_fake_fake > 0.6:
        print("\n  DIAGNOSIS: WEAK BIAS toward fake — model partially learns but is biased")
        print("  Possible causes: consistency loss too strong, or real_weight overcorrection")
    elif avg_p_fake_real < 0.4 and avg_p_fake_fake > 0.6:
        print("\n  DIAGNOSIS: MODEL WORKING — discriminates real from fake")
    elif avg_p_fake_real > avg_p_fake_fake:
        print("\n  DIAGNOSIS: INVERTED — model predicts real for fakes (label issue or severe bug)")
    else:
        print(f"\n  DIAGNOSIS: UNUSUAL PATTERN — needs manual inspection")

    if all_feat_v1:
        if inter_mean > 0.95:
            print("\n  CONFIRMED: Feature collapse detected (inter-sample cosine > 0.95)")
        elif inter_mean > 0.8:
            print("\n  WARNING: Partial feature collapse (inter-sample cosine > 0.8)")


if __name__ == "__main__":
    main()
