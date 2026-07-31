# Issue 14: RFAM Attention Conv Fidelity + Dead Class Removal

## Parent

PRD: [prd-12-rfam-mode-fidelity.md](./prd-12-rfam-mode-fidelity.md) — User Stories 8, 12

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Two small fidelity fixes in `models/attention/rfam.py`:

1. **3x3 attention convolution (Eq. 5).** `_AttentionBlock.conv2` currently uses `kernel_size=1` (1x1 conv producing the 2-channel attention map). The paper uses a 3x3 conv so the attention map has spatial context: change to `kernel_size=3, padding=1`. This changes output values but not shapes; the Detector's explicit per-scale `_AttentionBlock` instances (`rfam_low`/`rfam_mid`/`rfam_high`) are the supported path.

2. **Remove the dead `RFAM` registry class.** The `@ATTENTIONS.register("rfam")` class holds an `nn.ModuleList` of `num_scales` attention blocks but its forward only ever uses `scales[0]` — three blocks of silent dead weights, only instantiated by tests and the registry, never by the Detector. Remove the class and its registration, and update the tests that exercise it (`tests/unit/test_rfam.py`, registry test) to cover the supported per-scale `_AttentionBlock` path instead. (Alternatively, if removal would break an external contract, wire the ModuleList so forward uses all scales — but removal is preferred per the PRD; the Detector path must remain the supported one.)

Both modes share this module (`rfam` and `rfam_core`); both integration smokes must keep passing.

## Acceptance criteria

- [ ] `_AttentionBlock.conv2` has `kernel_size == 3` and `padding == 1`; output attention shapes unchanged `[B, 1, H, W]`, values in [0, 1]
- [ ] The dead `RFAM` registry class (unused ModuleList) is removed and its registration is gone; no dead weights remain in the attention path
- [ ] Tests covering the removed class are updated to the `_AttentionBlock` per-scale path; registry test updated accordingly
- [ ] No shape or API change for the Detector: `forward_rfam` / `forward_rfam_core` outputs unchanged
- [ ] `rfam` and `rfam_core` 1-epoch integration smokes pass; all existing unit tests pass

## Relevant source

- Reference: `RFAM/src/rgb_frequency_attention_module.py` (ground truth)
- PRD Implementation Decisions: `docs/issues/prd-12-rfam-mode-fidelity.md` §RFAM attention module
