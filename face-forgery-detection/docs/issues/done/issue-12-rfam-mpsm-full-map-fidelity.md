# Issue 12: RFAM MPSM Full-Map Fidelity

## Parent

PRD: [prd-12-rfam-mode-fidelity.md](./prd-12-rfam-mode-fidelity.md) — User Stories 1-6, 13

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Restore the paper's second-order local-relation supervision in the `rfam` training mode: the Multi-scale Patch Similarity Module (MPSM) computes the paper's per-scale fused similarity map (RFAM Eq. 6-10) and the classifier consumes the FULL flattened k²×k² map (625-d for k=5), supervised by full-map MSE against the GT similarity.

Current behavior to replace: 6-stream weighted concatenation upsampled to the largest spatial size, followed by a row-mean reduction to `[B, 1, k, k]`, with a `Linear(k², 2)` head and a trainer-side row-mean reshape of the GT map. All three conspire to destroy the pairwise patch-relational signal; the row-mean on the GT side (`_reshape_gt_sim`) must be removed in the same change or shapes break.

The reference implementation (ground truth): `RFAM/src/multiscale_patch_similarity_module.py` — `fuse_streams` computes `U = A1⊙U1 + A2⊙U2` per scale, `resize_and_concat` resizes low/mid DOWN to the high map's spatial size (bicubic; bilinear is acceptable — pick one and document it in a docstring), `patch_similarities` returns the full k²×k² cosine map scaled `(sim+1)/2`. The user's unofficial reference repo classifies the full 625-d vector.

End-to-end behavior after this slice:

- Fusion (`models/fusion/mpsm.py`): `compute` receives the six `(feature, attention)` stream tuples and produces per-scale `A1⊙U1 + A2⊙U2`; low/mid fused maps are resized DOWN to the high map's spatial size; channel-concat → `[B, 728+728+2048, H_high, W_high]`; partition into k×k patches (zero-pad non-divisible edges), flatten, L2-normalize, pairwise cosine via bmm, scale `(sim+1)/2`; returns the FULL `[B, k², k²]` map — no row-mean, no diagonal removal. The `(feature, attention)` tuple contract is unchanged.
- Classifier head (`models/detector.py`): for MPSM fusion `head_in = k²·k²` (625 for k=5), `Linear(625, 2)` + weighted CE (config `ce`, `real_weight: 4.0` already set in `rfam.yaml` — unchanged).
- Trainer (`trainer/rfam_trainer.py`): remove the `_reshape_gt_sim` row-mean; both prediction and GT flow as full k²×k² maps into `similarity_mse`. `model_out["gt_sim"]` keeps flowing to the composite loss.
- Dataset side: `make_similarity_map` already returns the full k²×k² map (Eq. 8-9, threshold 0.15) — no change, but it needs tests.

No config changes: `rfam.yaml` stays as-is (`fusion: mpsm`, `patch_size: 5`, `similarity_mse` weight 10.0 = the paper's λ₁).

## Acceptance criteria

- [ ] `MPSM.compute` returns `[B, k², k²]` for k=5 on the real low/mid/high stream shapes, and on non-divisible spatial sizes (padding path)
- [ ] Per-scale fusion is exactly `A1⊙U1 + A2⊙U2`: `compute` output equals a hand-computed per-scale fused map (allclose) on random tensors
- [ ] The concatenated map's spatial size equals the HIGH-level map's size, not the max of the three scales
- [ ] Similarity values in [0, 1]; identical patches produce similarity 1
- [ ] Detector with MPSM fusion builds a `Linear(625, 2)` head for k=5 and the full forward pass (rgb, freq → logits) runs
- [ ] `make_similarity_map` matches Eq. 9 on constructed binary masks (e.g., all-fake patch pair → s=1; real-vs-fake pair → s=1−1=0)
- [ ] `rfam_trainer` no longer row-means the GT map; 1-epoch integration smoke on synthetic data passes with `similarity_mse` non-None and decreasing over the epoch
- [ ] Gradient hook on the similarity-map output confirms gradients reach the MPSM path during the smoke run
- [ ] All existing unit and integration tests pass (registry, config, detector, rfam trainer, rfam integration)

## Relevant source

- Reference: `RFAM/src/multiscale_patch_similarity_module.py` (sibling repo, ground truth)
- PRD Implementation Decisions: `docs/issues/prd-12-rfam-mode-fidelity.md` §MPSM, §Classifier head, §Trainer
