# Issue 13: RFAM Attention Gating in Dual-Stream Forward

## Parent

PRD: [prd-12-rfam-mode-fidelity.md](./prd-12-rfam-mode-fidelity.md) — User Story 7

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Restore the paper's sequential attention gating in the dual-stream forward pass: attention-weighted features feed the next backbone block (`U_mid = block_2(U_low ⊙ A_low)`), as in the reference `RFAM/src/trainer.py` lines 77-102.

Current behavior: `_process_dual_stream` runs `block_1 → block_2 → block_3` on the raw RGB and frequency streams, then computes attention maps on each scale's features. Attention is never applied inside the backbone — the deep blocks process un-attended features.

Target behavior in `models/detector.py` `_process_dual_stream` (identical math to the reference):

```
U1_low, U2_low = block_1(rgb), block_1(freq)
A1_low, A2_low = rfam_low(U1_low, U2_low)
U1_mid = block_2(U1_low * A1_low)
U2_mid = block_2(U2_low * A2_low)
A1_mid, A2_mid = rfam_mid(U1_mid, U2_mid)
U1_high = block_3(U1_mid * A1_mid)
U2_high = block_3(U2_mid * A2_mid)
A1_high, A2_high = rfam_high(U1_high, U2_high)
```

The six-tuple fed to the fusion module remains `(feature, attention)` per scale with the UN-attended features (as in the reference `outputs_list`) — the fusion's internal `A⊙U` math is unchanged by this slice.

This applies to BOTH modes (`forward_rfam` and `forward_rfam_core`) since they share `_process_dual_stream`; the `rfam_core` integration smoke must keep passing (PRD 13 shares this machinery — do not change the rfam_core-specific flow: concat fusion, two-view batch, `feat_v1`/`feat_v2` split).

## Acceptance criteria

- [ ] On a fixed-seed synthetic input, the mid-level features equal `block_2(u1_low * a1_low)` / `block_2(u2_low * a2_low)` exactly (allclose), and likewise for the high level
- [ ] The low-level features feeding the fusion are the raw `block_1` outputs (un-attended), per the reference `outputs_list`
- [ ] No shape changes anywhere: `forward_rfam` still returns `logits` + `pred_sim`; `forward_rfam_core` still returns `logits` + `feat_v1`/`feat_v2`
- [ ] `rfam` mode 1-epoch integration smoke passes; `rfam_core` mode 1-epoch integration smoke passes
- [ ] All existing unit tests pass (detector, rfam, rfam trainer, rfam core trainer)

## Relevant source

- Reference: `RFAM/src/trainer.py` lines 77-102 (ground truth)
- PRD Implementation Decisions: `docs/issues/prd-12-rfam-mode-fidelity.md` §Attention gating
