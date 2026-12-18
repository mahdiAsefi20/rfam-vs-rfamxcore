# Issue 9: RFAMxCORE Mode Training Pipeline

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 10-13, 17, 44-50

## Type

AFK

## Blocked by

Issues 1-7 (all component modules)

## What to build

Full RFAMxCORE-mode training pipeline composing: Xception backbone + RFAM attention + Concat fusion + CE/consistency loss + FF++ dataset with 3-tuples + TwoTransform for dual-view. Reuses the same Trainer class structure as RFAM mode but with different forward pass and loss computation.

### Detector Model — RFAMxCORE Forward Pass

The `Detector` class from Issue 8 supports both modes via config. In RFAMxCORE mode:

```python
class RFAMxCOREDetector(nn.Module):
    def __init__(self, backbone, attention, fusion, num_classes=2):
        pass

    def forward(self, rgb_v1, freq_v1, rgb_v2, freq_v2):
        """
        RFAMxCORE mode forward pass:
        1. Process view 1:
           block_1(rgb_v1) → U1_low_v1, block_1(freq_v1) → U2_low_v1
           RFAM(U1_low_v1, U2_low_v1) → A1_low_v1, A2_low_v1
           ... through block_3 ...
           Get features feat_v1 = concat(U1_high_v1 * A1 + U2_high_v1 * A2)

        2. Process view 2 (same weights):
           block_1(rgb_v2) → U1_low_v2, block_2(freq_v2) → U2_low_v2
           ... get feat_v2 ...

        3. Classifier on concatenated features:
           logits = head(cat(feat_v1, feat_v2))

        Returns: {
            "logits": (B, 2),
            "feat_v1": (B, D),
            "feat_v2": (B, D)
        }
        """
        pass
```

**Key difference from RFAM mode:** No MPSM, no similarity map. Features from both views are concatenated and classified, then split for consistency loss.

### Trainer — RFAMxCORE Mode (`trainer/rfam_core_trainer.py`)

Based on `RFAMxCORE/src/trainer.py` (274 lines):

```python
class RFAMxCORETrainer:
    def __init__(self, model, dataset, config):
        pass

    def train_epoch(self, epoch):
        """
        RFAMxCORE training:
        1. Get (rgb, freq, label) from dataset
        2. TwoTransform already applied in dataset → returns ([rgb_v1, rgb_v2], [freq_v1, freq_v2], label)
        3. Forward: model(rgb_v1, freq_v1, rgb_v2, freq_v2)
        4. Loss = CE(logits, labels) + α * ConsistencyLoss(feat_v1, feat_v2)
        """
        pass

    def validate(self, epoch):
        pass
```

**Data flow with TwoTransform:**
```
Dataset.__getitem__:
  rgb = load_image(path)
  freq = freq_cue(rgb)
  if two_transform:
      rgb_v1, rgb_v2 = TwoTransform(rgb)
      freq_v1, freq_v2 = TwoTransform(freq)
      return [rgb_v1, rgb_v2], [freq_v1, freq_v2], label
  else:
      return rgb, freq, label
```

**Consistency loss computation:**
```python
# After model forward:
feat_v1 = output["feat_v1"]  # (B, D)
feat_v2 = output["feat_v2"]  # (B, D)
consistency_loss = consistency_loss_fn(feat_v1, feat_v2)
total_loss = ce_loss + consistency_rate * consistency_loss
```

### Example Config (`configs/rfam_core.yaml`)

```yaml
training_mode: rfam_core
backbone:
  name: xception
  fc_in_features: 3504
attention:
  name: rfam
  num_scales: 3
fusion:
  name: concat
loss:
  - name: ce
    weight: 1.0
    real_weight: 4.0
  - name: consistency_cos
    weight: 0.1
dataset:
  name: ffpp
  root: /data/FF++
  quality: c23
  split_json: /data/FF++/splits.json
augmentation:
  name: RaAug
  two_transform: true
optimizer:
  lr: 0.001
  weight_decay: 0.0001
training:
  epochs: 100
  batch_size: 16
  patience: 5
  amp: true
  checkpoint_dir: checkpoints/
mlflow:
  experiment_name: rfam_core_baseline
```

### Config Flag Switching

Switching between RFAM and RFAMxCORE is a single config change:

```bash
# RFAM mode
python train.py --config configs/rfam.yaml

# RFAMxCORE mode
python train.py --config configs/rfam_core.yaml
```

Or override via CLI:
```bash
python train.py --config configs/rfam.yaml training_mode=rfam_core
```

### Project Structure

```
src/
├── models/
│   └── detector.py          # supports both modes
├── trainer/
│   ├── __init__.py
│   ├── rfam_trainer.py       # RFAM mode (Issue 8)
│   ├── rfam_core_trainer.py  # RFAMxCORE mode
│   └── common.py
├── train.py
└── configs/
    ├── rfam.yaml             # (Issue 8)
    └── rfam_core.yaml
```

## Acceptance criteria

- [ ] Detector supports RFAMxCORE forward pass with dual-view input
- [ ] TwoTransform creates two augmented views in dataset
- [ ] Forward pass: dual-stream on both views, concatenated features
- [ ] Consistency loss (Cos/L1/L2 configurable) between view features
- [ ] Loss = CE + weighted consistency loss
- [ ] Trainer runs RFAMxCORE training loop
- [ ] Checkpoint format matches RFAM mode (same structure, `training_mode: "rfam_core"`)
- [ ] Same MLflow integration as RFAM mode
- [ ] Same CLI entry point, different config: `python train.py --config configs/rfam_core.yaml`
- [ ] Config flag `training_mode` switches between modes
- [ ] 1 epoch of training on synthetic data completes without errors

## Relevant source

- `RFAMxCORE/src/trainer.py` — 274-line RFAMxCORE training loop (reference)
- `RFAMxCORE/src/main.py` — entry point, consistency loss setup
- `RFAMxCORE/src/consistency_loss.py` — 40-line consistency loss definitions
- `RFAMxCORE/src/datasets/base_dataset.py` — 3-tuple dataset for consistency mode
- `RFAMxCORE_RGBONLY/src/trainer.py` — 299-line RGB-only variant (reference for forward pass differences)
