# PRD 12: RFAM Mode Fidelity Fixes (MPSM + Attention + Frequency Cue)

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 9, 14, 16, 24, 26-30, 33, 38, 59-60, 62-64

## Type

PRD — ready-for-agent

## Status

ready-for-agent

## Problem Statement

The `rfam` training mode (config `configs/rfam.yaml`) runs without errors, but it does not implement the algorithm described in the RFAM paper ("Local Relation Learning for Face Forgery Detection", AAAI 2021, Eq. 1-13) — so it cannot reproduce the paper's reported performance. A paper-to-code fidelity audit found that the paper's core contribution — the second-order local-relation supervision via the Multi-scale Patch Similarity Module (MPSM) — is structurally destroyed in the implementation, and the attention/frequency machinery deviates from the paper in ways that change the algorithm. The segmentation branch (Eq. 12) is deliberately excluded by the user and is NOT part of this PRD.

Observed symptom: training converges to roughly plain-Xception levels (~86-90% on FF++ NT c23) instead of the paper's NT-LQ ACC 89.31% (paper Table 2) / all-LQ 91.47% ACC, 95.21% AUC (paper Table 1).

## Solution

Restore paper fidelity for the four RFAM components, in priority order:

1. MPSM computes the paper's per-scale fused similarity map and supervises it with the full-map MSE against the GT similarity (Eq. 6-10).
2. RFAM attention gates the streams sequentially: attention-weighted features feed the next backbone block (paper Fig. 1).
3. RFAM attention map uses a 3x3 conv (Eq. 5) instead of 1x1.
4. Frequency-aware cue matches Eq. 1-3: hard triangular high-pass mask applied in the DCT domain of the pre-normalization image.

## User Stories

1. As a researcher, I want the MPSM to fuse each scale by summing the attention-weighted RGB and frequency streams (`A1⊙U1 + A2⊙U2`, Eq. 6), so that the multi-scale feature map matches the paper.
2. As a researcher, I want the low/mid fused maps resized DOWN to the high-level map's spatial size before concatenation (Eq. 6-7, `H̃=H_high`), so that the patch similarity is computed at the deepest semantic scale.
3. As a researcher, I want the MPSM to output the full k²×k² cosine similarity map (Eq. 7, scaled to [0,1]) without row-averaging, so that pairwise patch relations — the local-relation signal — are preserved.
4. As a researcher, I want the classifier head to consume the flattened full similarity map (k²×k² = 625 for k=5, as in Eq. 7 + Sec. 3.4), so that classification sees the complete second-order pattern.
5. As a researcher, I want the similarity-MSE loss (Eq. 10) to compare full k²×k² prediction vs full k²×k² GT map (weight λ₁=10 per the paper's Implementation section), so that the second-order supervision is exactly what the paper defines.
6. As a researcher, I want the GT similarity map (dataset side) to keep the full k²×k² shape from the mask (Eq. 8-9, threshold 0.15, `s_ij = 1 − (p_i − p_j)²`), so that no structural information is discarded on the supervision side.
7. As a researcher, I want attention-gated features to feed the next backbone block (`U_mid = block_2(U_low·A_low)`), so that the deep blocks process attention-highlighted regions as in the paper's two-stream design.
8. As a researcher, I want the RFAM attention map produced by a 3x3 convolution (Eq. 5), so that attention has spatial context.
9. As a researcher, I want the frequency cue computed by hard triangular high-pass filtering in the DCT domain (Eq. 2: F sets the triangle of length α on the top-left corner to 0), so that only the intended frequency band is suppressed.
10. As a researcher, I want the frequency cue computed from the pre-normalization [0,1] image (not the ImageNet-normalized tensor), so that the DCT input domain matches the paper and the reference implementation.
11. As a researcher, I want the frequency cue kept as a 3-channel representation (as in the reference implementation), so that the shared pretrained Xception stem stays usable.
12. As a researcher, I want the dead `num_scales` ModuleList in the RFAM registry class removed or wired, so that no silent dead weights exist in the codebase.
13. As a developer, I want unit tests for MPSM and FrequencyCue, so that regressions in these paper-critical modules are caught.

## Implementation Decisions

### MPSM (`models/fusion/mpsm.py`)

- `compute` receives the six raw stream maps + attention maps and produces the paper's fused multi-scale map:
  1. Per-scale fusion: `Ũ_low = A1_low⊙U1_low + A2_low⊙U2_low` (same for mid, high) — Eq. 6.
  2. Resize `Ũ_low`, `Ũ_mid` DOWN to `Ũ_high`'s spatial size (bilinear interpolate; the reference implementation uses bicubic — acceptable either way, pick one and document it), then channel-concat → `[B, 3504, H_high, W_high]` — Eq. 6-7.
  3. Partition into k×k patches (zero-pad edges), flatten per-patch vectors, L2-normalize, pairwise cosine via bmm, scale `(sim+1)/2` — Eq. 7.
  4. Return the FULL `[B, k², k²]` map. No row-mean, no diagonal removal (matches the paper's Eq. 7 and the user's unofficial reference repo which classifies the full 625-d vector).
- Remove the current behavior: 6-stream concatenation, upsampling to the largest spatial size, and the row-mean reduction.

### Classifier head (`models/detector.py`)

- For MPSM fusion, `head_in = k²·k² = 625` (flattened similarity map), replacing the current `k² = 25`.
- Head stays `Linear(625, 2)` + weighted CE as already configured (`ce`, `real_weight: 4.0` in `rfam.yaml`). (The paper uses sigmoid + binary CE on ŷ; softmax CE on 2 logits is behaviorally equivalent for 2 classes — no change required.)

### Attention gating (`models/detector.py`)

- In the dual-stream forward pass, gate before each transition: `u1_mid = block_2(u1_low * a1_low)`, `u2_mid = block_2(u2_low * a2_low)`, and same before `block_3`. The maps fed to MPSM are the gated features (identical math to the paper's `A⊙U`).
- Applies to BOTH modes (`forward_rfam` and `forward_rfam_core`) since they share `_process_dual_stream`.

### RFAM attention module (`models/attention/rfam.py`)

- `_AttentionBlock.conv2`: `Conv2d(in_channels, 2, kernel_size=1)` → `kernel_size=3, padding=1` (Eq. 5).
- Remove the unused `RFAM(num_scales=3)` class or wire its ModuleList correctly; the Detector's explicit per-scale `_AttentionBlock` instances are the supported path.

### Frequency cue (`frequency/dct.py`)

- Replace the soft L∞-pyramid mask with the paper's hard triangle: zero the region `{(u,v) : u/u_max + v/v_max < α}` (α=0.33), matching the reference `high_pass_filter` loop.
- Input domain: compute the DCT on the grayscale of the augmented image in [0,1] float (pre-Normalize), per the reference implementation's docstring ("input image after augmentation").
- Keep 3-channel replication (reference `dct2rgb` stacks the IDCT result 3×) so the pretrained stem conv accepts it.
- Keep clipping only to the valid [0,1] range (reference clips to uint8 [0,255]); do NOT half-wave rectify in the DCT/IDCT float domain (current `np.clip(freq, 0, None)` is removed).
- Dataset plumbing (`datasets/base_dataset.py`): compute the frequency cue from the un-normalized view and normalize it with the same mean/std as RGB (the reference applies the identical transform to the freq image).

### Config / wiring

- `rfam.yaml` stays as-is (`fusion: mpsm`, `patch_size: 5`, `ce` weight 1.0 / `real_weight: 4.0`, `similarity_mse` weight 10.0, λ₁=10 matches the paper).
- Trainer `rfam_trainer.py`: remove the `_reshape_gt_sim` row-mean (both prediction and GT are now full k²×k² maps); `model_out["gt_sim"]` keeps flowing to the composite loss.
- `LossComposite.similarity_mse` path remains as the mechanism (no change needed once shapes are full maps).

## Testing Decisions

Good tests verify external behavior: tensor shapes and the mathematical properties of each paper component, not internal implementation details.

- **MPSM unit tests** (new, `tests/`):
  - Output shape `[B, k², k²]` for k=5 on synthetic multi-scale inputs (including non-divisible spatial sizes — padding path).
  - Per-scale fusion correctness: `compute` equals `A1⊙U1 + A2⊙U2` per scale on random tensors (allclose).
  - Resize direction: the concatenated map's spatial size equals the HIGH-level map's size, not the max.
  - Similarity values in [0,1]; identical patches → 1.
- **FrequencyCue unit tests** (new, `tests/`):
  - Hard mask: DCT coefficients in the triangle region are exactly 0 after filtering; outside the triangle unchanged.
  - Input domain: operates on [0,1] float, returns same spatial shape, 3 channels.
  - α=0.33 default; mask matches the reference `high_pass_filter` on the same input.
- **GT similarity tests**: `make_similarity_map` output matches Eq. 9 on a constructed binary mask (e.g., all-fake patch pair → s=1; real-vs-fake pair → s=1−1=0).
- **Integration**: 1-epoch smoke run on synthetic data in `rfam` mode — `similarity_mse` is non-None (previously it silently no-oped outside the rfam trainer), decreases over the epoch, and gradients reach the MPSM path (hook on the similarity output).
- Prior art: existing tests in `tests/` (registry/config/xception conventions).

## Out of Scope

- Segmentation branch and `L_seg` (Eq. 12) — deliberately excluded by the user.
- `rfam_core` mode fixes — covered by PRD 13.
- Hyperparameter tuning, new backbones, cross-dataset evaluation.

## Further Notes

- Reference ground truth: RFAM paper (AAAI'21) Eq. 1-13 and the Implementation section (Adam, lr 2e-4, batch 32, wd 1e-5, 50 epochs, lr halved every 10 epochs — current config already matches); the user's unofficial reference repo (`RFAM/src/multiscale_patch_similarity_module.py`, `rfam.py` module `rgb_frequency_attention_module.py`, `frequency_aware_cue.py`); DeepfakeBench `lrl_detector.py` (per-scale sum, resize down, non-diagonal 240-d classification variant).
- Expected impact (paper Table 4 ablation): MPSM alone is worth +1.4 ACC / +1.2 AUC over no-MPSM; full RFAM reaches 91.47% ACC / 95.21% AUC (all-LQ) and 89.31% ACC on NT-LQ.
