# Issue 10: Inference + Evaluation

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 51-57

## Type

AFK

## Blocked by

Issue 8 (RFAM Training Pipeline), Issue 9 (RFAMxCORE Training Pipeline)

## What to build

Inference pipeline that loads saved checkpoints and runs evaluation on test sets, plus evaluation metrics computation. Supports both RFAM and RFAMxCORE forward passes from the same inference script.

### Inference Script (`inference.py`)

Based on `RFAM/src/inference.py` (181 lines) and `RFAMxCORE/src/inference.py` (168 lines).

```python
class Inferencer:
    def __init__(self, checkpoint_path, device="cuda"):
        """
        Loads checkpoint, determines training_mode, initializes model.
        """
        pass

    def run(self, data_root, split="test", output_dir=None):
        """
        Runs inference on test set.

        Args:
            data_root: path to dataset
            split: "test", "val", or "custom"
            output_dir: directory to save predictions and heatmaps

        Returns:
            metrics: dict with accuracy, AUC, TDR values
            predictions: list of (path, score, label) tuples
        """
        pass

    def _forward_batch(self, batch):
        """
        Dispatches to correct forward pass based on training_mode:
        - "rfam": dual-stream forward, returns logits + similarity map
        - "rfam_core": dual-view forward, returns logits + features
        """
        pass

    def generate_heatmaps(self, batch, output_dir):
        """
        Optional: generates attention heatmaps from RFAM attention maps.
        Overlays attention on input images for visualization.
        """
        pass
```

**Key behaviors:**
- Loads checkpoint and determines `training_mode` from saved metadata
- Dispatches to correct forward pass (RFAM vs RFAMxCORE)
- Runs inference on entire test set
- Computes and returns metrics
- Optionally generates attention heatmaps

### Checkpoint Loading

```python
def load_checkpoint(path):
    ckpt = torch.load(path)
    model = build_model_from_config(ckpt['config'])
    model.load_state_dict(ckpt['model'])
    # Load RFAM states if available
    if 'rfam_low' in ckpt:
        model.rfam_low.load_state_dict(ckpt['rfam_low'])
        model.rfam_mid.load_state_dict(ckpt['rfam_mid'])
        model.rfam_high.load_state_dict(ckpt['rfam_high'])
    return model, ckpt['training_mode']
```

### Evaluation Metrics (`evaluation/metrics.py`)

```python
def compute_accuracy(predictions, labels):
    """Top-1 accuracy."""
    pass

def compute_auc(predictions, labels):
    """Area under ROC curve."""
    pass

def compute_tdr(predictions, labels, fpr_thresholds=[0.001, 0.0001]):
    """
    True Detection Rate at given False Positive Rates.
    TDR = TPR at FPR = threshold.
    """
    pass
```

**Metrics computed:**
- Accuracy (top-1)
- AUC (area under ROC curve)
- TDR at FPR=0.001
- TDR at FPR=0.0001

### Per-Manipulation-Type Evaluation

```python
def evaluate_per_manipulation(model, dataset):
    """
    Evaluates separately on each FF++ manipulation type:
    - DeepFakes (DF)
    - Face2Face (F2F)
    - FaceSwap (FS)
    - NeuralTextures (NT)

    Returns dict of metrics per manipulation type.
    """
    pass
```

### Cross-Dataset Evaluation

```python
def cross_dataset_eval(checkpoint_path, train_dataset="ffpp", test_dataset="celebdf"):
    """
    Evaluates generalization: train on FF++, test on Celeb-DF/DFD.
    """
    pass
```

### Heatmap Generation

Based on `RFAM/src/inference.py` heatmap section:

```python
def generate_attention_heatmap(model, image, freq_cue):
    """
    1. Run forward pass, capture attention maps A1, A2
    2. Upsample attention maps to image resolution
    3. Apply colormap (jet/viridis)
    4. Overlay on original image
    5. Save as PNG

    Generates heatmaps showing what the model focuses on:
    - RGB attention (A1): what spatial patterns in RGB are important
    - Frequency attention (A2): what frequency artifacts are important
    - Combined: weighted sum of both
    """
    pass
```

### CLI Entry Point

```python
# Usage:
# python inference.py --checkpoint checkpoints/best_rfam.pth --data-root /data/FF++ --output-dir results/
# python inference.py --checkpoint checkpoints/best_rfam_core.pth --data-root /data/Celeb-DF --heatmap
```

### Project Structure

```
src/
├── inference.py
├── evaluation/
│   ├── __init__.py
│   └── metrics.py
└── visualization/
    ├── __init__.py
    └── heatmaps.py
```

## Acceptance criteria

- [ ] Loads checkpoint and determines training_mode automatically
- [ ] Runs inference on test set with correct forward pass per mode
- [ ] Outputs predictions, accuracy, AUC, and TDR at FPR=0.001 and FPR=0.0001
- [ ] Evaluates across all four FF++ manipulation types (DF, F2F, FS, NT)
- [ ] Cross-dataset evaluation (train on FF++, test on Celeb-DF/DFD)
- [ ] Optional heatmap generation from attention maps for visualization
- [ ] Heatmaps overlay attention on input images with colormap
- [ ] CLI: `python inference.py --checkpoint path/to/ckpt.pth --data-root path/`
- [ ] No `is not` string comparisons (bug #14 fix) — uses `!=`
- [ ] Unit tests: metric computation correctness, output shapes, checkpoint loading

## Relevant source

- `RFAM/src/inference.py` — 181-line inference with similarity map heatmaps
- `RFAMxCORE/src/inference.py` — 168-line inference with concat fusion
- `RFAMxCORE_RGBONLY/src/inference.py` — 168-line inference (still uses dual-stream, mismatch with RGB-only training)
- `RFAM/src/utils.py` — evaluate function with accuracy/AUC computation
