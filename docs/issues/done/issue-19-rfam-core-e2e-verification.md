# Issue 19: rfam_core End-to-End Consistency Verification

## Parent

PRD: [prd-13-rfam-core-mode-fidelity.md](./prd-13-rfam-core-mode-fidelity.md) — User Story 9

## Type

AFK

## Blocked by

- [issue-16-core-consistency-loss-fidelity.md](./issue-16-core-consistency-loss-fidelity.md) (squared loss in place)
- [issue-17-dfdc-selim-official-pipeline.md](./issue-17-dfdc-selim-official-pipeline.md) (decorrelating augmentation in place)

## What to build

The end-to-end verification that the rfam_core consistency signal is alive: extend the 1-epoch synthetic integration smoke (`tests/integration/test_rfam_core_training.py`) so it asserts the paper-critical behavior, not just that training runs.

Currently the consistency term is dead on arrival: measured loss ≈ 0.016 at step 50 and ≈ 0.0034 by step 2500, with view cosine ≈ 0.94-0.99 at initialization. With the squared loss (issue 16) and the true DFDC_selim augmentation (issue 17) the term must start meaningfully above that floor and actually decrease over the epoch.

Follow the existing smoke's structure (synthetic dataset, Xception pretrained=False, concat fusion, 7008-d features, LossComposite with ce + consistency_cos). Assert on the recorded per-batch loss values:

- First-batch/early consistency loss is meaningfully > 0 (not ≈ 0.003 — e.g., assert > 0.01 on the early batches)
- Consistency loss decreases over the epoch (later batches lower than early batches)
- The total loss is no longer dominated entirely by the classification term (the consistency term contributes a non-negligible share of the total at the start of the epoch)

Also keep the shared-machinery checks honest: issues 13-15 (PRD 12) already require the rfam_core smoke to stay green with attention gating, the 3x3 attention conv, and the hard-triangle frequency cue in place — do not loosen those criteria.

## Acceptance criteria

- [ ] Integration smoke asserts early-epoch consistency loss > 0.01 (not the ~0.003 collapse)
- [ ] Integration smoke asserts consistency loss decreases from early to late batches within the epoch
- [ ] Integration smoke asserts the consistency term is a non-negligible share of total loss at epoch start
- [ ] Full `rfam_core` integration suite passes; existing `rfam` mode integration tests unaffected

## Relevant source

- PRD Testing Decisions: `docs/issues/prd-13-rfam-core-mode-fidelity.md` §Testing decisions → Integration
- Prior art: `tests/integration/test_rfam_core_training.py`, `tests/integration/test_rfam_training.py`
