# Issue 4: Frequency Cue Pipeline (DCT)

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 26-28

## Type

AFK

## Blocked by

None — can start immediately (standalone module)

## What to build

DCT-based high-pass frequency extraction pipeline that creates the frequency-aware cue from RGB images.

### Frequency Cue Module (`frequency/dct.py`)

Based on the existing implementations in `RFAM/src/frequency_aware_cue.py` (139 lines), `RFAMxCORE/src/frequency_aware_cue.py` (150 lines), and `RFAMxCORE_RGBONLY/src/frequency_aware_cue.py` (150 lines).

**Interface:**
```python
class FrequencyCue(nn.Module):
    def __init__(self, alpha=0.33, mode="highpass"):
        """
        Args:
            alpha: cutoff frequency parameter (0-1). Default 0.33.
                   Controls how much low-frequency content is filtered out.
                   Lower alpha = more aggressive filtering.
            mode: "highpass" or "midpass" filter type
        """
        pass

    def forward(self, x):
        """
        Args:
            x: RGB images, shape (B, 3, H, W), values in [0, 1]
        Returns:
            freq_cue: frequency-aware cue, shape (B, 3, H, W)
                      (grayscale replicated to 3 channels)
        """
        pass
```

**Internal pipeline:**
1. Convert RGB to grayscale: `0.299*R + 0.587*G + 0.114*B` → `(B, 1, H, W)`
2. Apply 2D DCT per image in batch
3. Apply triangular mask:
   - **High-pass:** `mask(u,v) = 1 - tri(u/v_max, v/v_max, alpha)` — keeps high frequencies
   - **Mid-pass:** `mask(u,v) = tri(u/v_max, v/v_max, alpha+0.2) - tri(u/v_max, v/v_max, alpha)` — keeps mid frequencies
4. Apply inverse DCT
5. Replicate grayscale to 3 channels: `(B, 1, H, W)` → `(B, 3, H, W)`

**Key implementation details:**
- DCT and inverse DCT can use `scipy.fft.dctn` / `scipy.fft.idctn` or a pure PyTorch implementation
- The triangular mask is defined in the frequency domain: `tri(u, v) = max(0, 1 - max(|u|, |v|) / (alpha * N))`
- Must handle batched input efficiently (loop over batch or vectorized)
- The `RFAMxCORE` version handles both single images and lists of images (for TwoTransform)

### Frequency-Aware Cue in Training Flow

The frequency cue is computed once per image during dataset `__getitem__` and stored alongside the RGB image. It is NOT computed on-the-fly during training (to avoid redundant DCT computations).

In the dataset:
```python
def __getitem__(self, idx):
    rgb = load_image(self.paths[idx])
    freq = self.freq_cue(rgb)  # precomputed during init or on first access
    label = self.labels[idx]
    # RFAM mode: return (rgb, freq, label, sim_map, path)
    # RFAMxCORE mode: return (rgb, freq, label)
```

### Project Structure

```
src/frequency/
├── __init__.py
└── dct.py
```

## Acceptance criteria

- [ ] Converts RGB to grayscale, applies 2D DCT, applies mask, applies inverse DCT
- [ ] Configurable cutoff α (default 0.33) controls how much low-frequency content is filtered
- [ ] Supports high-pass and mid-pass filter modes via config
- [ ] Output shape matches input shape `(B, 3, H, W)`
- [ ] High-pass filter removes low-frequency content (verified by comparing energy spectra before/after)
- [ ] Handles both single images `(B, 3, H, W)` and lists of images (for TwoTransform)
- [ ] No `from tkinter.dnd import Tester` import (bug #13 fix)
- [ ] Unit tests: output shape, high-pass effect (energy comparison), round-trip consistency, batched input, single-image input

## Relevant source

- `RFAM/src/frequency_aware_cue.py` — 139-line DCT pipeline with triangular mask (reference)
- `RFAMxCORE/src/frequency_aware_cue.py` — 150-line variant handling lists for TwoTransform
- `RFAMxCORE_RGBONLY/src/frequency_aware_cue.py` — 150-line variant (identical to RFAMxCORE)
