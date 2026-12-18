# Issue 3: RFAM Attention Module

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 21-22

## Type

AFK

## Blocked by

None — can start immediately (standalone module, no dependencies on other new code)

## What to build

The RGB-Frequency Attention Module (RFAM) that produces two attention maps from dual-stream features.

### RFAM Module (`models/attention/rfam.py`)

Based on the existing implementations in `RFAM/src/rgb_frequency_attention_module.py` (23 lines) and `RFAMxCORE/src/rgb_frequency_attention_module.py` (25 lines).

**Interface:**
```python
class RFAM(nn.Module):
    def __init__(self, in_channels, num_scales=3):
        """
        Args:
            in_channels: number of channels in input feature maps
            num_scales: number of attention scale instances (default 3: low/mid/high)
        """
        pass

    def forward(self, U_1, U_2):
        """
        Args:
            U_1: RGB stream features, shape (B, C, H, W)
            U_2: Frequency stream features, shape (B, C, H, W)
        Returns:
            A_1: RGB attention map, shape (B, 1, H, W), values in [0, 1]
            A_2: Frequency attention map, shape (B, 1, H, W), values in [0, 1]
        """
        pass
```

**Internal architecture:**
1. Concatenate `U_1` and `U_2` channel-wise → `(B, 2*C, H, W)`
2. `Conv2d(2*C, C, kernel_size=1)` → `(B, C, H, W)`
3. `BatchNorm2d(C)`
4. `ReLU()`
5. `Conv2d(C, 2, kernel_size=1)` → `(B, 2, H, W)`
6. `Sigmoid()` → values in [0, 1]
7. Split along channel dim → `A_1 (B, 1, H, W)`, `A_2 (B, 1, H, W)`

**Important:** Use `Sigmoid` (not Softmax). The original RFAM paper uses sigmoid. The bug fix PRD noted this as a bug in the original RFAM code — the attention weights should NOT sum to 1 per pixel. Each stream gets independent [0,1] weighting.

**Configurable parameters:**
- `in_channels` — channels in input features (must match backbone output)
- `num_scales` — how many RFAM instances to create (one per scale: low/mid/high)

**Registration:** `@ATTENTIONS.register("rfam")`

### Project Structure

```
src/models/
├── __init__.py
└── attention/
    ├── __init__.py
    └── rfam.py
```

## Acceptance criteria

- [ ] RFAM accepts two feature maps `(U_1, U_2)` of shape `(B, C, H, W)`
- [ ] Returns two attention maps `(A_1, A_2)` of shape `(B, 1, H, W)`
- [ ] Attention maps are in `[0, 1]` range (sigmoid output)
- [ ] Configurable number of attention scale instances (default 3: low/mid/high)
- [ ] Multiple RFAM instances work independently (different weights per scale)
- [ ] Registered in `ATTENTIONS` registry
- [ ] Unit tests: output shapes for various input sizes, value range [0, 1], gradient flow through both streams, registry registration

## Relevant source

- `RFAM/src/rgb_frequency_attention_module.py` — 23-line reference implementation (Conv→BN→ReLU→Conv→Sigmoid)
- `RFAMxCORE/src/rgb_frequency_attention_module.py` — 25-line variant (identical architecture)
- `RFAMxCORE_RGBONLY/src/rgb_frequency_attention_module.py` — 25-line variant (present but unused in RGB-only training)
