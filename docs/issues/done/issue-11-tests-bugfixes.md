# Issue 11: Tests + Bug Fixes + Code Quality

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 58-72

## Type

AFK

## Blocked by

Issues 1-10 (all code must exist to test it)

## What to build

Comprehensive test suite covering all modules, plus verification that all 14 documented RFAM bugs are fixed in the unified codebase.

### Test Suite Structure

```
tests/
├── conftest.py              # shared fixtures (synthetic data, model instances)
├── unit/
│   ├── test_registry.py
│   ├── test_config.py
│   ├── test_xception.py
│   ├── test_rfam.py
│   ├── test_mpsm.py
│   ├── test_concat_fusion.py
│   ├── test_losses.py
│   ├── test_frequency.py
│   ├── test_transforms.py
│   ├── test_datasets.py
│   └── test_metrics.py
├── integration/
│   ├── test_rfam_training.py
│   ├── test_rfam_core_training.py
│   └── test_inference.py
└── pytest.ini
```

### Shared Fixtures (`conftest.py`)

```python
import pytest
import torch

@pytest.fixture
def random_rgb():
    """Batch of random RGB images, (2, 3, 299, 299)"""
    return torch.randn(2, 3, 299, 299)

@pytest.fixture
def random_features():
    """Batch of random feature maps, (2, 64, 37, 37)"""
    return torch.randn(2, 64, 37, 37)

@pytest.fixture
def synthetic_dataset():
    """Tiny synthetic dataset for integration tests (10 images)"""
    pass

@pytest.fixture
def rfam_config():
    """Minimal RFAM config dict"""
    pass

@pytest.fixture
def rfam_core_config():
    """Minimal RFAMxCORE config dict"""
    pass
```

### Unit Tests

#### `test_registry.py`

```python
def test_register_and_retrieve():
    """Register a component, retrieve it by name"""

def test_list_registered():
    """list() returns all registered names"""

def test_duplicate_registration_raises():
    """Registering same name twice raises ValueError"""

def test_unknown_name_raises():
    """get() with unknown name raises KeyError with available names"""

def test_all_five_registries_exist():
    """BACKBONES, ATTENTIONS, FUSIONS, LOSSES, DATASETS all exist"""
```

#### `test_rfam.py`

```python
def test_rfam_output_shapes():
    """RFAM produces correct output shapes for various input sizes"""

def test_rfam_value_range():
    """Attention maps are in [0, 1] (sigmoid output)"""

def test_rfam_gradient_flow():
    """Gradients flow through both input streams"""

def test_rfam_multiple_scales():
    """Multiple RFAM instances work independently"""
```

#### `test_mpsm.py`

```python
def test_mpsm_output_shape():
    """MPSM returns (B, 1, k, k) similarity map"""

def test_mpsm_cosine_range():
    """Cosine similarity values in [0, 1]"""

def test_mpsm_patch_partitioning():
    """Correct number of patches for given k"""

def test_mpsm_different_stream_counts():
    """MPSM handles varying numbers of input streams"""
```

#### `test_losses.py`

```python
def test_ce_with_weights():
    """CE loss with class weights gives correct values"""

def test_ce_known_input():
    """CE loss for known logit/label pair matches manual computation"""

def test_similarity_mse():
    """Similarity MSE computes correct mean squared error"""

def test_consistency_cos():
    """ConsistencyCosLoss returns 1 - cos_sim"""

def test_consistency_l1():
    """ConsistencyL1Loss computes L1 distance"""

def test_consistency_l2():
    """ConsistencyL2Loss computes L2 distance"""

def test_composite_weighted_sum():
    """LossComposite computes correct weighted sum"""

def test_composite_gradient_flow():
    """Gradients flow through all loss components"""
```

#### `test_frequency.py`

```python
def test_frequency_output_shape():
    """Frequency cue output matches input shape"""

def test_high_pass_removes_low_freq():
    """High-pass filter reduces low-frequency energy"""

def test_roundtrip_consistency():
    """DCT → mask → IDCT preserves high-frequency content"""

def test_batched_input():
    """Handles batched input correctly"""

def test_single_image():
    """Handles single image (no batch dim)"""
```

#### `test_transforms.py`

```python
def test_two_transform_produces_two_views():
    """TwoTransform returns two independently augmented images"""

def test_none_augmentation():
    """'None' augmentation still applies ToTensor + Normalize"""

def test_all_augmentation_strategies():
    """All strategies (None, RE, RandCrop, RaAug, DFDC_selim) produce correct shapes"""

def test_augmentation_not_overridden():
    """Config augmentation is respected, not silently overridden"""
```

### Integration Tests

#### `test_rfam_training.py`

```python
def test_rfam_one_epoch():
    """
    Run 1 epoch of RFAM training on synthetic data.
    Verify:
    - Training completes without errors
    - Loss decreases (or at least doesn't explode)
    - Checkpoint is saved
    - Metrics are logged
    """

def test_rfam_checkpoint_resume():
    """
    Train 1 epoch, save checkpoint, resume from checkpoint.
    Verify training continues from correct epoch.
    """
```

#### `test_rfam_core_training.py`

```python
def test_rfam_core_one_epoch():
    """
    Run 1 epoch of RFAMxCORE training on synthetic data.
    Verify:
    - Training completes without errors
    - TwoTransform creates two views
    - Consistency loss is computed
    - Loss decreases
    """

def test_rfam_core_checkpoint_resume():
    """
    Train 1 epoch, save checkpoint, resume from checkpoint.
    """
```

#### `test_inference.py`

```python
def test_inference_from_checkpoint():
    """
    Train 1 epoch → save checkpoint → load checkpoint → run inference.
    Verify:
    - Predictions have correct shapes
    - Accuracy, AUC, TDR are computed
    - No errors in forward pass
    """

def test_inference_both_modes():
    """
    Verify inference works for both RFAM and RFAMxCORE checkpoints.
    """
```

### Bug Fixes Verification (All 14)

All bugs from `RFAM/docs/PRD-bug-fixes-model-learning.md` must be verified as fixed:

| # | Bug | Verification |
|---|-----|-------------|
| 1 | `training.sh` runs inference not training | `train.py` launches training by default |
| 2 | Default mode is "inference" | Default mode is "train" in config |
| 3 | `input()` debug calls in dataset | No `input()` calls in any dataset code |
| 4 | CelebDF/DFFD/DFDCP broken constructors | CelebDFDataset constructs correctly |
| 5 | Optimizer recreated every 10 epochs | LR adjusted in-place, no recreation |
| 6 | Augmentation silently overridden | Config augmentation is respected |
| 7 | Test dataset uses train_augs | Test dataset uses test_augs |
| 8 | `--shuffle` flag broken | `--shuffle` uses `store_true`/`store_false` |
| 9 | RFAM uses Sigmoid not Softmax | RFAM uses Sigmoid (correct per paper) |
| 10 | Checkpoint saves on both acc AND auc | Checkpoint saves on acc OR auc |
| 11 | Paired-image lookup fails silently | Clear error message on missing pair |
| 12 | FFpp uses O(n) list membership | Uses `set` for O(1) lookup |
| 13 | Unused tkinter import | No tkinter import anywhere |
| 14 | `is not` instead of `!=` | All string comparisons use `!=` |

### Code Quality Checks

```bash
# Run all tests
pytest tests/ -v

# Linting
ruff check src/ tests/

# Type checking (if using mypy)
mypy src/
```

### Project Structure

```
tests/
├── conftest.py
├── unit/
│   ├── test_registry.py
│   ├── test_config.py
│   ├── test_xception.py
│   ├── test_rfam.py
│   ├── test_mpsm.py
│   ├── test_concat_fusion.py
│   ├── test_losses.py
│   ├── test_frequency.py
│   ├── test_transforms.py
│   ├── test_datasets.py
│   └── test_metrics.py
├── integration/
│   ├── test_rfam_training.py
│   ├── test_rfam_core_training.py
│   └── test_inference.py
└── pytest.ini
```

## Acceptance criteria

- [ ] All unit tests pass
- [ ] All integration tests pass
- [ ] All 14 documented bugs are fixed (no regressions)
- [ ] `pytest tests/ -v` runs clean with no warnings
- [ ] No `input()` calls in any source code
- [ ] No hardcoded paths in source code
- [ ] No debug print statements
- [ ] Linting passes (`ruff check src/ tests/`)
- [ ] Tests use small synthetic inputs (no dependency on real data)
- [ ] Tests are independent (no test depends on another test's state)
- [ ] Each test verifies external behavior (shapes, values), not implementation details

## Relevant source

- `RFAM/docs/PRD-bug-fixes-model-learning.md` — 14 documented bugs to verify as fixed
- `RFAMxCORE/src/test_dataloader.py` — manual debug script (reference for what NOT to do)
- `RFAMxCORE_RGBONLY/src/test_dataloader.py` — identical manual debug script
