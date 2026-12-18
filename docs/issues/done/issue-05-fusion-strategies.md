# Issue 5: Fusion Strategies (MPSM + Concat)

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 3, 14-15, 23-25

## Type

AFK

## Blocked by

Issue 2 (Xception Backbone), Issue 3 (RFAM Attention)

## What to build

Two fusion strategies that combine dual-stream features with attention maps:

1. **MPSM** — Multi-scale Patch Similarity Module (RFAM mode)
2. **Concat** — Direct concatenation (RFAMxCORE mode)

### MPSM (`models/fusion/mpsm.py`)

Based on `RFAM/src/multiscale_patch_similarity_module.py` (124 lines).

**Interface:**
```python
class MPSM:
    def __init__(self, patch_size=5):
        """
        Args:
            patch_size: k for k×k patch grid (default 5)
        """
        self.k = patch_size

    def compute(self, fused_streams):
        """
        Args:
            fused_streams: list of (feature_map, attention_map) tuples
                          feature_map: (B, C, H, W)
                          attention_map: (B, 1, H, W)
        Returns:
            similarity_map: (B, 1, k, k) — patch cosine similarity matrix
        """
        pass
```

**Internal pipeline:**
1. For each `(feature_map, attention_map)` pair, apply attention: `weighted = feature_map * attention_map`
2. Resize all weighted maps to common spatial dimensions (H, W from the highest-resolution stream)
3. Concatenate along channel dim → `(B, C_total, H, W)`
4. Partition into k×k patches: reshape to `(B, C_total, k, h_patch, k, w_patch)`
5. Flatten each patch: `(B, C_total, k*k, h_patch*w_patch)`
6. Compute cosine similarity between all patch pairs → `(B, 1, k*k, k*k)`
7. Reshape to `(B, 1, k, k)` — the similarity map

**Note:** MPSM is a plain Python class, not an `nn.Module`. It has no learnable parameters. The similarity computation is deterministic.

**Registration:** `@FUSIONS.register("mpsm")`

### Concat Fusion (`models/fusion/concat.py`)

Based on the fusion logic in `RFAMxCORE/src/trainer.py` and `RFAMxCORE/src/inference.py`.

**Interface:**
```python
class ConcatFusion:
    def __init__(self):
        pass

    def compute(self, fused_streams):
        """
        Args:
            fused_streams: list of (feature_map, attention_map) tuples
        Returns:
            concatenated: (B, C_total) — flattened concatenated features
        """
        pass
```

**Internal pipeline:**
1. For each `(feature_map, attention_map)` pair, apply attention: `weighted = feature_map * attention_map`
2. Resize all weighted maps to common spatial dimensions
3. Global average pooling each: `(B, C, H, W)` → `(B, C)`
4. Concatenate along feature dim → `(B, C_total)`

**Registration:** `@FUSIONS.register("concat")`

### Classifier Head Adaptation

The classifier head changes based on fusion strategy:

- **MPSM mode:** Input is flattened similarity map `k*k = 25` features (if k=5). With multi-scale (3 scales), total = `3 * 25 = 75` or `625` depending on feature dimensions. `fc_in_features=625`.
- **Concat mode:** Input is concatenated features from all scales. `fc_in_features=3504`.

The head is part of the `Detector` model (Issue 8/9), not the fusion module itself.

### Project Structure

```
src/models/
├── __init__.py
└── fusion/
    ├── __init__.py
    ├── mpsm.py
    └── concat.py
```

## Acceptance criteria

- [ ] MPSM accepts list of `(feature_map, attention_map)` tuples, returns similarity map `(B, 1, k, k)`
- [ ] MPSM patch grid size k is configurable (default 5)
- [ ] MPSM computes cosine similarity — values in `[0, 1]` range
- [ ] MPSM is a plain Python class (no learnable parameters)
- [ ] Concat fusion accepts same input, returns concatenated features `(B, C_total)`
- [ ] Both registered in `FUSIONS` registry
- [ ] Unit tests: MPSM output shape, similarity value range [0,1], concat output shape, registry registration, attention application correctness

## Relevant source

- `RFAM/src/multiscale_patch_similarity_module.py` — 124-line MPSM reference (patch partitioning, cosine similarity)
- `RFAMxCORE/src/trainer.py` — lines 100-130: concat fusion logic in training loop
- `RFAMxCORE/src/inference.py` — lines 80-100: concat fusion in inference
