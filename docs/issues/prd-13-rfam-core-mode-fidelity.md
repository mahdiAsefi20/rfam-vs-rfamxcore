# PRD 13: RFAMxCORE Mode Fidelity Fixes (Consistency Loss + Augmentation + Shared Machinery)

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 10-11, 15, 17, 31, 39, 41-42, 65

## Type

PRD — ready-for-agent

## Status

ready-for-agent

## Problem Statement

The `rfam_core` training mode (config `configs/rfam_core.yaml`) runs without errors, but neither of the combined methods actually operates:

- The CORE consistency term is **dead on arrival**: measured `batch_loss_consistency_cos` is 0.016 at step 50 and 0.0034 by step 2500 — the two augmented views of the same face already have fused-feature cosine ≈ 0.94–0.99 at initialization (empirically verified), so the loss is trivially satisfied and its gradient is ~60x weaker than the official CORE configuration.
- The RFAM machinery shared with `rfam` mode (attention gating, attention conv kernel, frequency cue) deviates from the RFAM paper in the same ways as PRD 12.

Root causes per the audit: (1) the consistency loss formula is `mean(1−cos)` instead of the paper's `mean((1−cos)²)` (CORE paper Eq. 1-2; official `ConsistencyCos` uses `MSELoss(cos, 1)`); (2) the augmentation named `DFDC_selim` is a torchvision approximation missing the official pipeline's JPEG compression, noise, and blur — the very components that decorrelate the two views; (3) class weights are 1/1 instead of the papers' (4, 1); (4) the batch-half view-pairing has no guard.

Observed symptom: loss is very low from the start and accuracy plateaus at ~86-90% (plain-pretrained-Xception territory; RFAM paper Table 2: Xception NT-LQ = 79.14%, full RFAM = 89.31%).

## Solution

Restore paper fidelity for the CORE-specific components, plus the shared RFAM machinery fixes:

1. Consistency loss matches CORE Eq. 1-2 exactly: `mean((1 − cos)²)`.
2. `DFDC_selim` matches the official CORE `transform.py` albumentations pipeline (JPEG compression, noise, blur, photometric shifts).
3. Classification loss is weighted CE with (4, 1) class weights per both papers (replacing focal 1/1).
4. Config validation fails fast when `two_transform` is disabled in `rfam_core` mode (the forward pass splits the batch in half and pairs views).
5. Shared machinery fixed as in PRD 12: attention gating, 3x3 attention conv, hard-triangle frequency cue on the pre-normalization domain.

## User Stories

1. As a researcher, I want the consistency loss to penalize `(1 − cos(f₁,f₂))²` between L2-normalized view features (CORE Eq. 1-2), so that the loss and its gradient match the paper.
2. As a researcher, I want the two views of the same image to be meaningfully decorrelated (JPEG compression, noise, blur), so that the consistency loss has signal to enforce instead of being satisfied at initialization.
3. As a researcher, I want the `DFDC_selim` augmentation to be the official pipeline from the CORE repo, so that cross-paper comparability is preserved.
4. As a researcher, I want the classification loss to weight real samples ×4 (papers' (4, 1) setting), so that the class imbalance is handled as in both papers.
5. As a researcher, I want an explicit error when running `rfam_core` mode without `two_transform`, so that the view-pairing assumption can never silently produce garbage pairs.
6. As a researcher, I want the consistency weight α to remain configurable (current default 2.0 matches the paper's in-dataset best, Table 3), so that I can tune it without code changes.
7. As a researcher, I want the same shared-machinery fixes as PRD 12 (attention gating, 3x3 attention conv, frequency cue), so that the RFAM part of the combination is faithful.
8. As a researcher, I want the concat fusion + 7008-d feature for the consistency loss kept as-is (per the original design intent of this mode), so that the mode's architecture is unchanged.
9. As a developer, I want unit tests for the consistency loss and the DFDC_selim augmentation, so that these two paper-critical components are regression-proof.

## Implementation Decisions

### Consistency loss (`losses/consistency.py`)

- `ConsistencyCosLoss.forward`: L2-normalize both feature tensors, compute pairwise cosine per row, return `((1 − cos).pow(2)).mean()` — numerically equivalent to the official `MSELoss(cos, ones)`.
- Feature inputs remain `model_out["feat_v1"]` / `model_out["feat_v2"]` (the two batch halves from `detector.forward_rfam_core`).
- `consistency_l1` / `consistency_l2` variants stay as-is (the paper's ablation shows cosine is best).

### DFDC_selim augmentation (`transforms/augmentations.py`)

- Replace the torchvision approximation with the official CORE `transform.py` pipeline (albumentations):
  `ImageCompression(quality_lower=60, quality_upper=100, p=0.5)`, `GaussNoise(p=0.1)`, `GaussianBlur(blur_limit=3, p=0.05)`, `HorizontalFlip()`, `OneOf(LongestMaxSize(299, INTER_CUBIC/INTER_AREA/INTER_LINEAR))`, `PadIfNeeded(299, 299)`, `OneOf(RandomBrightnessContrast, FancyPCA, HueSaturationValue, p=0.7)`, `ToGray(p=0.2)`, `ShiftScaleRotate(shift=0.1, scale=0.2, rotate=10, p=0.5)`, `Normalize(imagenet)`, `ToTensorV2()`.
- albumentations is already a dependency (`RFAMxCORE/requirements.txt`); confirm the torchvision `transforms.Compose` wrapper used by the other augmentations is preserved for `TwoTransform` compatibility (wrap the albumentations callable so `TwoTransform` still receives one callable).
- Other augmentation names (`None`, `RE`, `RandCrop`, `RaAug`) are unchanged; note `RaAug`/`RE` remain valid CORE-compatible options via config.

### Classification loss (`configs/rfam_core.yaml` + losses)

- Switch the loss config from `focal` (weights 1/1) to `ce` with `real_weight: 4.0` (fake weight 1.0), matching both papers and the existing `rfam.yaml` convention.
- The CE applies to both views' logits (all 2B samples), as the CORE paper Eq. 4 and the official trainer do (`label = [label, label]`).

### View-pairing guard (`src/train.py` / `config.py`)

- Validate at startup: if `training_mode == "rfam_core"` and `augmentation.two_transform != true`, raise a clear configuration error explaining that the forward pass splits the batch in half for consistency pairing.
- Keep `forward_rfam_core`'s `feat[:even_size]` truncation (batch is always even when two views are concatenated; the guard makes the assumption explicit).

### Shared machinery (same as PRD 12)

- Attention gating in `_process_dual_stream` (gated features feed the next block).
- `_AttentionBlock.conv2` kernel 3x3, padding 1.
- Frequency cue: hard triangle mask (α=0.33) applied in the DCT domain of the pre-normalization [0,1] image; 3-channel replication kept; remove the half-wave rectification in the DCT/IDCT float domain.
- These fixes must not change the `rfam_core`-specific flow (concat fusion, two-view batch structure, `feat_v1`/`feat_v2` split).

## Testing Decisions

Good tests verify external behavior: the mathematical definition of the loss and the statistical properties of the augmentation, not implementation details.

- **Consistency loss unit tests** (new, `tests/`):
  - Identical normalized vectors → loss 0.
  - Orthogonal vectors → loss 1.
  - Hand-computed `(1 − cos)²` matches on random pairs (allclose).
  - Batch-half pairing: a stacked batch `[v1s; v2s]` produces per-pair losses equal to computing pairs explicitly.
  - Gradient sanity: backward produces non-zero grads on both view branches.
- **DFDC_selim augmentation unit tests** (new, `tests/`):
  - Two draws on the same image produce decorrelated views in a pretrained-Xception feature space (cosine clearly below the current ~0.97 collapse; assert < 0.95 on a fixed seed set).
  - JPEG compression path is exercised (seed the pipeline and verify outputs differ from the no-compression path on synthetic flat images with compression artifacts).
  - Output shape `[3, 299, 299]`, dtype float, ImageNet-normalized range.
- **Config validation test**: `rfam_core` mode without `two_transform` raises.
- **Integration**: 1-epoch smoke run on synthetic data in `rfam_core` mode — consistency loss starts meaningfully > 0 (not ~0.003) and decreases over the epoch; total loss is no longer dominated entirely by the classification term.
- Prior art: existing tests in `tests/` (registry/config/xception conventions).

## Out of Scope

- MPSM / similarity-MSE in this mode (by design — this mode is concat fusion + consistency per the original issue-09 design).
- Segmentation branch.
- Hyperparameter search (α, batch size 8 vs the papers' 32 — batch size stays configurable).
- Cross-dataset evaluation.

## Further Notes

- Ground truth: CORE paper (CVPRW'22) Eq. 1-5 and Sec. 4.2 (Adam lr 2e-4, CE weights (4,1), α=2 in-dataset best / α=1 with DFDC_selim for cross-dataset; the official repo README used rate 100 with DFDC_selim for FF++ runs); official repo files `src/consistency_loss.py` (ConsistencyCos = MSE(cos, 1)) and `src/transform.py` (DFDC_selim pipeline).
- Expected effect: with the squared loss and the true augmentation, at feature cosine ≈ 0.85 the gradient factor is `2α(1−cos)` ≈ 0.6 (vs ~0.06 currently) — the consistency term regains real influence; combined with PRD 12's fixes this mode should approach the RFAM paper's NT-LQ ACC 89.31% rather than the current ~86-90% plain-Xception floor.
- PRD 12 and this PRD share the detector/attention/frequency modules; implement the shared items once and verify both modes' smoke tests.
