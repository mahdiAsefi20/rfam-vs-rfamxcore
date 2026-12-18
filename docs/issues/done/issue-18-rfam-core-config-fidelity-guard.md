# Issue 18: rfam_core Config Fidelity + View-Pairing Guard

## Parent

PRD: [prd-13-rfam-core-mode-fidelity.md](./prd-13-rfam-core-mode-fidelity.md) — User Stories 4, 5, 6

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Two configuration-level fixes for `rfam_core` mode:

1. **Classification loss weights (4, 1).** `configs/rfam_core.yaml` currently uses `focal` with real/fake weights 1/1. Switch to the same `ce` convention as `rfam.yaml`: `name: ce`, `weight: 1.0`, `real_weight: 4.0` (fake weight 1.0) — matching both papers' class-imbalance handling. The CE applies to both views' logits (all 2B samples, as `forward_rfam_core` already emits logits over the full batch), so no code change beyond the config.

2. **View-pairing guard.** The rfam_core forward pass splits the batch in half and pairs views; running without `two_transform` silently produces garbage pairs. Add a fast-fail validation: if `training_mode == "rfam_core"` and `augmentation.two_transform != true`, raise a clear `ValueError` explaining the view-pairing assumption. Put it in `validate_config` (`src/config.py`, preferred — unit-testable, applies to CLI and test configs alike) or at `train()` startup, and cover it with a unit test. Keep `forward_rfam_core`'s `feat[:even_size]` truncation as-is (the guard makes the even-batch assumption explicit).

No change: the consistency weight α stays configurable via the existing `loss` entry — `consistency_cos weight: 2.0` in `rfam_core.yaml` matches the paper's in-dataset best (Table 3) and remains tunable from the config file.

## Acceptance criteria

- [ ] `rfam_core.yaml` loss section uses `ce` with `weight: 1.0` and `real_weight: 4.0` (no `focal`, no 1/1 weights)
- [ ] A config with `training_mode: rfam_core` and `two_transform: false` raises a clear error naming the view-pairing assumption
- [ ] `rfam_core.yaml` itself (two_transform: true) validates cleanly; `rfam.yaml` and other modes unaffected
- [ ] Unit test added for the guard; existing config tests pass
- [ ] `rfam_core` 1-epoch integration smoke passes with the new loss config

## Relevant source

- PRD Implementation Decisions: `docs/issues/prd-13-rfam-core-mode-fidelity.md` §Classification loss, §View-pairing guard
- Ground truth: CORE paper Eq. 4; official trainer `label = [label, label]`
