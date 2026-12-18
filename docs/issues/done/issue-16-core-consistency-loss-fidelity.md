# Issue 16: CORE Consistency Loss Squared Fidelity

## Parent

PRD: [prd-13-rfam-core-mode-fidelity.md](./prd-13-rfam-core-mode-fidelity.md) — User Stories 1, 9

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Make `ConsistencyCosLoss` match CORE Eq. 1-2 exactly. The current implementation returns `mean(1 − cos)` between L2-normalized view features; the paper and the official `ConsistencyCos` (which is `MSELoss(cos, ones)`) penalize the SQUARED deviation: `mean((1 − cos)²)`.

At the measured feature cosine ≈ 0.85, the squared form restores the gradient factor `2α(1−cos)` ≈ 0.6 instead of the current ≈ 0.06 — the consistency term regains real influence over training.

End-to-end behavior after this slice:

- `losses/consistency.py`: `ConsistencyCosLoss.forward` L2-normalizes both feature tensors, computes pairwise cosine per row, returns `((1 − cos).pow(2)).mean()`. Numerically equivalent to the official `MSELoss(cos, ones)`.
- Inputs remain `model_out["feat_v1"]` / `model_out["feat_v2"]` (the two batch halves from the detector's rfam_core forward). No shape or interface change.
- `consistency_l1` / `consistency_l2` variants stay as-is (the paper's ablation shows cosine is best).
- Existing unit tests must be updated where the new math changes expectations (`TestConsistencyCosLoss.test_opposite_features_max_loss` currently expects `1 − (−1) = 2`; under the squared loss it becomes `(1 − (−1))² = 4`).

## Acceptance criteria

- [ ] Identical normalized vectors → loss 0 (allclose)
- [ ] Orthogonal vectors → loss 1 (allclose)
- [ ] Opposite vectors → loss 4 (allclose)
- [ ] Hand-computed `(1 − cos)²` matches on random pairs (allclose)
- [ ] Batch-half pairing: a stacked batch `[v1s; v2s]` produces per-pair losses equal to computing pairs explicitly
- [ ] Backward produces non-zero gradients on both view branches
- [ ] Existing consistency-loss tests updated and green; `rfam_core` 1-epoch integration smoke passes with the new loss

## Relevant source

- PRD Implementation Decisions: `docs/issues/prd-13-rfam-core-mode-fidelity.md` §Consistency loss
- Ground truth: CORE paper (CVPRW'22) Eq. 1-2; official repo `src/consistency_loss.py` (`ConsistencyCos` = MSE(cos, 1))
