# Issue 2: Xception Backbone

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 18-20

## Type

AFK

## Blocked by

Issue 1 (Registry + Config)

## What to build

An Xception backbone with configurable `fc_in_features` and split-block methods, plus a timm wrapper that adapts any timm model to the same interface.

### Xception Backbone (`models/backbones/xception.py`)

Based on the existing implementations in `RFAM/src/xception.py` (263 lines) and `RFAMxCORE/src/xception.py` (265 lines), with the following unified interface:

**Constructor parameters:**
- `fc_in_features` — number of input features to the classifier head (625 for RFAM mode, 3504 for RFAMxCORE mode)
- `num_classes` — output classes (default 2: real/fake)
- `pretrained` — whether to load ImageNet weights

**Required methods:**
- `forward(x)` — standard classification forward pass
- `block_1(x)` → features after first Xception block
- `block_2(x)` → features after second Xception block
- `block_3(x)` → features after third Xception block
- `block_4(x)` → features after fourth Xception block

**Key difference between modes:**
- RFAM mode: `fc_in_features=625`, `block_4` returns features only (similarity map is flattened)
- RFAMxCORE mode: `fc_in_features=3504`, `block_4` returns `(feature, output)` tuple for consistency loss

The backbone should handle both cases via a `return_tuple` flag on `block_4`.

**Registration:** `@BACKBONES.register("xception")`

### Timm Wrapper (`models/backbones/timm_backbone.py`)

Wraps any timm model to expose the same `block_1/2/3/4` interface by splitting at appropriate layer indices.

**Constructor parameters:**
- `model_name` — timm model name (e.g., "resnet50", "efficientnet_b0")
- `fc_in_features` — features fed to classifier head
- `num_classes` — output classes
- `pretrained` — whether to load pretrained weights

**Split point mapping** (approximate, depends on model):
- `block_1` → features before stage 2
- `block_2` → features before stage 3
- `block_3` → features before stage 4
- `block_4` → features after final pooling

**Registration:** `@BACKBONES.register("timm")`

### Project Structure

```
src/models/
├── __init__.py
└── backbones/
    ├── __init__.py
    ├── xception.py
    └── timm_backbone.py
```

## Acceptance criteria

- [ ] Xception backbone accepts `fc_in_features` parameter (default 625)
- [ ] `block_1(x)` through `block_4(x)` return intermediate feature maps at correct shapes
- [ ] `block_4` supports `return_tuple` mode for RFAMxCORE consistency loss
- [ ] Standard `forward(x)` works for simple classification
- [ ] Timm wrapper exposes `block_1/2/3/4` by splitting at appropriate layer indices
- [ ] Both register in `BACKBONES` registry
- [ ] Weight loading from pretrained checkpoints works
- [ ] Unit tests: forward pass shapes for both modes, block method shapes, registry registration, timm wrapper shapes

## Relevant source

- `RFAM/src/xception.py` — Xception with `fc_in_features=625`, `block_1/2/3/4` split methods (reference implementation)
- `RFAMxCORE/src/xception.py` — Xception with `fc_in_features=3504`, `block_4` returns `(feature, output)` tuple
- `RFAMxCORE_RGBONLY/src/xception.py` — Xception with `block_2` returning `(x, mid_feature)` for mid-level consistency
