# Issue 15: RFAM Frequency Cue Fidelity (Hard Triangle + Input Domain)

## Parent

PRD: [prd-12-rfam-mode-fidelity.md](./prd-12-rfam-mode-fidelity.md) — User Stories 9, 10, 11

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Restore the paper's frequency-aware cue (RFAM Eq. 1-3) end-to-end, from data pipeline through the DCT module:

**Mask (`frequency/dct.py`).** Replace the current soft L∞-pyramid mask with the paper's hard triangular high-pass mask: zero the DCT region `{(u, v) : u/u_max + v/v_max < α}` with α=0.33. The reference `high_pass_filter` loop zeroes `mask[i, j]` for `i < round(α·w)` and `j < round(α·w) − i − 1` — the analytic formula is equivalent; either spelling is acceptable, document which. Update the `midpass` branch consistently (or drop it if nothing wires it) so no stale soft-pyramid code remains.

**Input domain.** The cue must be computed from the PRE-normalization image: grayscale of the augmented image in [0, 1] float (the reference computes DCT on the image "after augmentation", before ImageNet Normalize). Currently the dataset feeds the already-ImageNet-normalized tensor into the cue.

**Output handling.** Keep the 3-channel replication (`dct2rgb` stacks the IDCT result 3×) so the pretrained stem accepts it. Keep clipping to the valid [0, 1] range only; REMOVE the half-wave rectification `np.clip(freq, 0, None)` in the DCT/IDCT float domain.

**Dataset plumbing (`datasets/base_dataset.py`).** Compute the frequency cue from the un-normalized view of the image and normalize the result with the same mean/std as the RGB view (the reference applies the identical transform to both). The dataset currently returns `freq = freq_cue(rgb)` where `rgb` is the already-transformed (normalized) tensor — restructure so the cue sees the [0, 1] float view, then applies the same Normalize.

## Acceptance criteria

- [ ] DCT coefficients inside the triangle region are exactly 0 after filtering; coefficients outside the triangle are unchanged (allclose) — verified on a random tensor
- [ ] Mask matches the reference `high_pass_filter` loop output on the same input (α=0.33 default)
- [ ] Module operates on a [0, 1] float input and returns the same spatial shape with 3 channels, values clipped to [0, 1] (no half-wave rectification artifacts)
- [ ] Dataset end-to-end: the frequency view is built from the un-normalized augmented view, and the returned frequency tensor has the same mean/std normalization as the RGB view
- [ ] `rfam` and `rfam_core` 1-epoch integration smokes pass with the new cue; all existing unit tests pass (frequency, datasets)

## Relevant source

- Reference: `RFAM/src/frequency_aware_cue.py` (ground truth — `high_pass_filter` loop, `dct2rgb`)
- PRD Implementation Decisions: `docs/issues/prd-12-rfam-mode-fidelity.md` §Frequency cue, §Dataset plumbing
