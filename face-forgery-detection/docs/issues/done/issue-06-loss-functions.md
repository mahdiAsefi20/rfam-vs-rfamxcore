# Issue 6: Loss Functions

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 29-34

## Type

AFK

## Blocked by

None — can start immediately (standalone module)

## What to build

All loss functions used by both training modes, plus a composite loss that computes weighted sums.

### CrossEntropyLoss (`losses/ce.py`)

```python
class WeightedCELoss(nn.Module):
    def __init__(self, real_weight=4.0, fake_weight=1.0):
        """
        Args:
            real_weight: weight for real class (default 4.0 for class imbalance)
            fake_weight: weight for fake class (default 1.0)
        """
        pass

    def forward(self, logits, labels):
        """
        Args:
            logits: (B, 2) — raw model output
            labels: (B,) — 0=fake, 1=real
        Returns:
            scalar loss
        """
        pass
```

Uses `nn.CrossEntropyLoss(weight tensor)` internally.

**Registration:** `@LOSSES.register("ce")`

### SimilarityMSE Loss (`losses/similarity.py`)

```python
class SimilarityMSELoss(nn.Module):
    def __init__(self):
        pass

    def forward(self, pred_sim, gt_sim):
        """
        Args:
            pred_sim: predicted similarity map from MPSM, (B, 1, k, k)
            gt_sim: ground-truth similarity map from dataset, (B, 1, k, k)
        Returns:
            scalar MSE loss
        """
        pass
```

Uses `nn.MSELoss()` internally. Only used in RFAM mode where dataset provides GT similarity maps.

**Registration:** `@LOSSES.register("similarity_mse")`

### Consistency Losses (`losses/consistency.py`)

Based on `RFAMxCORE/src/consistency_loss.py` (40 lines).

```python
class ConsistencyCosLoss(nn.Module):
    def forward(self, feat_v1, feat_v2):
        """
        Args:
            feat_v1: features from view 1, (B, D)
            feat_v2: features from view 2, (B, D)
        Returns:
            scalar: 1 - cosine_similarity (so minimizing loss maximizes similarity)
        """
        pass

class ConsistencyL1Loss(nn.Module):
    def forward(self, feat_v1, feat_v2):
        """L1 distance between view features"""
        pass

class ConsistencyL2Loss(nn.Module):
    def forward(self, feat_v1, feat_v2):
        """L2 distance between view features"""
        pass
```

**Key detail:** ConsistencyCosLoss returns `1 - cos_sim` (not `-cos_sim`) so that the loss is always non-negative and minimizing it maximizes feature similarity between views.

**Registration:**
- `@LOSSES.register("consistency_cos")`
- `@LOSSES.register("consistency_l1")`
- `@LOSSES.register("consistency_l2")`

### LossComposite (`losses/composite.py`)

```python
class LossComposite(nn.Module):
    def __init__(self, loss_configs):
        """
        Args:
            loss_configs: list of dicts, each with:
                - name: registered loss name
                - weight: scalar weight
                - **kwargs: passed to loss constructor
        """
        pass

    def forward(self, model_output, labels):
        """
        Computes weighted sum of all registered losses.

        Args:
            model_output: dict with keys depending on training mode:
                RFAM: {"logits": (B,2), "pred_sim": (B,1,k,k), "gt_sim": (B,1,k,k)}
                RFAMxCORE: {"logits": (B,2), "feat_v1": (B,D), "feat_v2": (B,D)}
            labels: (B,) — ground truth labels
        Returns:
            total_loss: scalar weighted sum
            loss_dict: dict of individual loss values for logging
        """
        pass
```

**Example config-driven composition:**
```yaml
loss:
  - name: ce
    weight: 1.0
    real_weight: 4.0
  - name: similarity_mse
    weight: 10.0
```

The composite loss automatically selects which losses apply based on the model output keys present.

### Project Structure

```
src/losses/
├── __init__.py
├── ce.py
├── similarity.py
├── consistency.py
└── composite.py
```

## Acceptance criteria

- [ ] CE loss accepts class weights, computes correct cross-entropy
- [ ] Similarity MSE computes mean squared error between two maps
- [ ] Consistency Cos/L1/L2 compute correct distances between feature tensors
- [ ] ConsistencyCosLoss returns `1 - cos_sim` (non-negative, minimized when features match)
- [ ] LossComposite weights and sums multiple losses correctly
- [ ] LossComposite returns both total scalar and individual loss dict for logging
- [ ] All losses return scalar tensors
- [ ] All registered in `LOSSES` registry
- [ ] Unit tests: CE with weights values, similarity MSE correctness, consistency Cos/L1/L2 values, composite weighting sum, gradient flow through all losses

## Relevant source

- `RFAMxCORE/src/consistency_loss.py` — 40-line reference for ConsistencyCos, ConsistencyL2, ConsistencyL1
- `RFAM/src/trainer.py` — lines 200-220: CE + MSE(similarity) loss composition
- `RFAMxCORE/src/trainer.py` — lines 150-170: CE + consistency loss composition
- `RFAMxCORE_RGBONLY/src/consistency_loss.py` — 40-line variant (identical to RFAMxCORE)
