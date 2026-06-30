# Issue 8: RFAM Mode Training Pipeline

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 9, 11-12, 14, 16, 44-50

## Type

AFK

## Blocked by

Issues 1-7 (all component modules)

## What to build

Full RFAM-mode training pipeline composing: Xception backbone + RFAM attention + MPSM fusion + CE/similarity loss + FF++ dataset with 5-tuples. Includes Trainer class, checkpoint management, MLflow tracking, and CLI entry point.

### Detector Model (`models/detector.py`)

The composed model that chains backbone + attention + fusion + head:

```python
class RFAMDetector(nn.Module):
    def __init__(self, backbone, attention, fusion, num_classes=2):
        """
        Args:
            backbone: registered backbone instance (e.g., Xception)
            attention: registered attention instance (e.g., RFAM)
            fusion: registered fusion instance (e.g., MPSM)
            num_classes: output classes (default 2)
        """
        pass

    def forward(self, rgb, freq):
        """
        RFAM mode forward pass:
        1. block_1(rgb) → U1_low, block_1(freq) → U2_low
        2. RFAM(U1_low, U2_low) → A1_low, A2_low
        3. block_2(U1_low * A1_low + U2_low * A2_low) → U1_mid, U2_mid (after re-splitting streams)
        4. RFAM(U1_mid, U2_mid) → A1_mid, A2_mid
        5. block_3(...) → U1_high, U2_high
        6. RFAM(U1_high, U2_high) → A1_high, A2_high
        7. MPSM([(U1_low, A1_low), (U1_mid, A1_mid), ...]) → similarity_map
        8. classifier(flatten(similarity_map)) → logits

        Returns: {"logits": (B, 2), "pred_sim": (B, 1, k, k)}
        """
        pass
```

**Note:** The exact forward flow must be carefully designed. The key question is whether streams are re-separated after attention weighting or if attention is applied additively. Reference `RFAM/src/trainer.py` lines 80-150 for the exact flow.

### Trainer (`trainer/rfam_trainer.py`)

Based on `RFAM/src/trainer.py` (426 lines), with all 14 bugs fixed:

```python
class RFAMTrainer:
    def __init__(self, model, dataset, config):
        """
        Args:
            model: RFAMDetector instance
            dataset: BaseDataset in RFAM mode
            config: OmegaConf config object
        """
        pass

    def train_epoch(self, epoch):
        """One training epoch with MPSM + similarity loss."""
        pass

    def validate(self, epoch):
        """One validation epoch."""
        pass

    def save_checkpoint(self, epoch, metrics, is_best=False):
        """
        Checkpoint format:
        {
            'model': state_dict,
            'rfam_low': rfam_low_state,
            'rfam_mid': rfam_mid_state,
            'rfam_high': rfam_high_state,
            'optimizer': optimizer_state,
            'acc': best_accuracy,
            'auc': best_auc,
            'epoch': best_epoch,
            'training_mode': 'rfam',
        }
        """
        pass

    def load_checkpoint(self, path):
        pass
```

**Bug fixes incorporated:**
- Optimizer LR adjusted in-place (no recreation) — bug #5
- Checkpoint saves when acc OR auc improves (not both) — bug #10
- Test dataset uses `test_augs` not `train_augs` — bug #7
- AMP uses `torch.amp.autocast` with device argument — bug #72
- DataParallel unwrapping handled correctly — bug #71

### MLflow Integration

Based on `RFAMxCORE_RGBONLY/src/main.py` (MLflow tracking section):

```python
def setup_mlflow(config):
    mlflow.set_experiment(config.mlflow.experiment_name)
    mlflow.start_run()
    mlflow.log_params(OmegaConf.to_container(config, resolve=True))

def log_metrics(metrics, epoch):
    mlflow.log_metrics(metrics, step=epoch)

def log_checkpoint(path):
    mlflow.log_artifact(path)
```

### CLI Entry Point (`train.py`)

```python
# Usage:
# python train.py --config configs/rfam.yaml
# python train.py --config configs/rfam.yaml training.lr=0.0001 training.batch_size=8
```

### Example Config (`configs/rfam.yaml`)

```yaml
training_mode: rfam
backbone:
  name: xception
  fc_in_features: 625
attention:
  name: rfam
  num_scales: 3
fusion:
  name: mpsm
  patch_size: 5
loss:
  - name: ce
    weight: 1.0
    real_weight: 4.0
  - name: similarity_mse
    weight: 10.0
dataset:
  name: ffpp
  root: /data/FF++
  quality: c23
  split_json: /data/FF++/splits.json
augmentation:
  name: RaAug
  two_transform: false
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
  experiment_name: rfam_baseline
```

### Project Structure

```
src/
├── models/
│   └── detector.py
├── trainer/
│   ├── __init__.py
│   ├── rfam_trainer.py
│   └── common.py          # checkpoint save/load, early stopping
├── train.py                # CLI entry point
└── configs/
    └── rfam.yaml
```

## Acceptance criteria

- [ ] Detector composes backbone + attention + fusion + head correctly
- [ ] Forward pass: dual-stream through blocks 1-3 with RFAM at each scale
- [ ] MPSM produces similarity map, head classifies flattened similarity map
- [ ] Loss = CE + weighted MSE on similarity maps
- [ ] Trainer runs full training loop with logging
- [ ] Checkpoint saves model + RFAM states + optimizer + metrics + training_mode
- [ ] Checkpoint loads correctly for resume
- [ ] Optimizer LR adjusted in-place (no recreation, momentum preserved)
- [ ] Checkpoint saves on acc OR auc improvement
- [ ] Early stopping with configurable patience
- [ ] AMP support with device argument
- [ ] MLflow logs params, metrics per epoch, best checkpoint as artifact
- [ ] CLI entry point: `python train.py --config configs/rfam.yaml`
- [ ] 1 epoch of training on synthetic data completes without errors

## Relevant source

- `RFAM/src/trainer.py` — 426-line RFAM training loop (reference implementation)
- `RFAM/src/main.py` — entry point, argparse, CometML setup
- `RFAMxCORE_RGBONLY/src/main.py` — MLflow integration pattern
- `RFAM/src/multiscale_patch_similarity_module.py` — MPSM usage in training
