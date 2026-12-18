# PRD: Unified Modular Deepfake Detection Project (`face-forgery-detection`)

## Problem Statement

The user has four versions of a deepfake detection method (RFAM, RFAMxCORE, RFAMxCORE_RGBONLY, RFAM_RGBONLY) with significant code duplication and inconsistencies across versions. Each version implements a different variant of the same core architecture — a dual-stream (RGB + Frequency) Xception-based detector with attention modules — but differs in feature fusion strategy, loss functions, experiment tracking, and forward pass behavior. This duplication makes research experimentation difficult, introduces bugs (14 documented in RFAM), and prevents systematic comparison of architectural choices. The user needs a single modular codebase that supports all variants through configuration, enables easy component swapping for research, and serves as a clean, maintainable foundation for future work.

## Solution

Build a unified modular project called `face-forgery-detection` using a Registry + Config pattern. The project will support two training modes (RFAM and RFAMxCORE) via YAML configuration, with pluggable backbones (Xception + timm), attention modules, fusion strategies, loss functions, and datasets. The codebase will be a fresh rewrite referencing all four existing versions, with all documented bugs fixed, MLflow experiment tracking, and comprehensive unit + integration tests.

## User Stories

### Registry & Configuration System

1. As a researcher, I want to register new backbone architectures via a decorator, so that I can add models without modifying existing code.
2. As a researcher, I want to register new attention modules via a decorator, so that I can experiment with different attention mechanisms.
3. As a researcher, I want to register new fusion strategies via a decorator, so that I can compare MPSM vs direct concatenation vs other approaches.
4. As a researcher, I want to register new loss functions via a decorator, so that I can compose custom loss combinations.
5. As a researcher, I want to register new datasets via a decorator, so that I can add new benchmarks without changing the training loop.
6. As a researcher, I want to load any registered component by name from a YAML config file, so that I can run experiments without code changes.
7. As a researcher, I want to override config values via command-line arguments, so that I can sweep hyperparameters quickly.
8. As a researcher, I want OmegaConf to validate my config at startup, so that I catch configuration errors before training begins.

### Training Modes

9. As a researcher, I want to run in RFAM mode (MPSM + similarity loss), so that I can reproduce the original RFAM paper results.
10. As a researcher, I want to run in RFAMxCORE mode (consistency loss), so that I can reproduce the CORE paper's consistency regularization approach.
11. As a researcher, I want to switch between RFAM and RFAMxCORE modes via a single config flag, so that I can compare the two approaches on the same dataset.
12. As a researcher, I want to configure the forward pass as dual-stream or RGB-only, so that I can experiment with the RGBONLY variant.
13. As a researcher, I want to enable or disable TwoTransform (two augmented views) via config, so that I can control whether consistency loss is applied.
14. As a researcher, I want the RFAM mode to use MPSM for feature fusion, so that I get the patch similarity matrix as in the original paper.
15. As a researcher, I want the RFAMxCORE mode to use direct concatenation for feature fusion, so that I get the simpler architecture from the CORE paper.
16. As a researcher, I want the RFAM mode to include GT mask generation and similarity map supervision, so that the MPSM learns the correct similarity pattern.
17. As a researcher, I want the RFAMxCORE mode to use consistency loss (Cos/L1/L2) between two augmented views, so that the model learns augmentation-invariant features.

### Model Architecture

18. As a researcher, I want to use Xception as the backbone with configurable `fc_in_features` (625 for RFAM mode, 3504 for RFAMxCORE mode), so that the classifier head adapts to the fusion strategy.
19. As a researcher, I want to use any timm model as the backbone, so that I can test ResNet, EfficientNet, etc.
20. As a researcher, I want the backbone to expose split-block methods (block_1, block_2, block_3, block_4), so that RFAM can insert attention at each scale.
21. As a researcher, I want to configure the number of attention scales (low/mid/high), so that I can experiment with different fusion granularities.
22. As a researcher, I want the RFAM module to produce two attention maps (A1, A2) via sigmoid, so that RGB and frequency streams are weighted independently.
23. As a researcher, I want the MPSM module to be configurable with patch grid size k (default 5), so that I can experiment with different similarity resolutions.
24. As a researcher, I want the MPSM module to compute cosine similarity between flattened patches, so that I get the second-order similarity pattern from the RFAM paper.
25. As a researcher, I want the classifier head to support both direct feature classification (RFAMxCORE) and flattened similarity map classification (RFAM mode).

### Frequency Processing

26. As a researcher, I want to apply DCT-based high-pass filtering to create the frequency-aware cue, so that the model sees frequency-domain artifacts.
27. As a researcher, I want to configure the frequency cutoff parameter α (default 0.33), so that I can control how much low-frequency content is filtered out.
28. As a researcher, I want to choose between high-pass and mid-pass DCT filters, so that I can experiment with different frequency bands.

### Loss Functions

29. As a researcher, I want to use cross-entropy loss with configurable class weights (default: real_weight=4.0), so that I can handle class imbalance.
30. As a researcher, I want to use MSE similarity loss comparing predicted vs ground-truth similarity maps, so that I can train the MPSM in RFAM mode.
31. As a researcher, I want to use cosine consistency loss between two augmented views, so that I can train augmentation-invariant features in RFAMxCORE mode.
32. As a researcher, I want to use L1 or L2 consistency loss as alternatives to cosine, so that I can compare different consistency penalties.
33. As a researcher, I want to compose multiple losses with configurable weights (e.g., `CE + 10*similarity + 1*segmentation`), so that I can tune the loss balance.
34. As a researcher, I want the total loss to be a weighted sum of all registered loss components, so that I can add or remove losses by editing the config.

### Datasets

35. As a researcher, I want a base dataset class that handles image loading, transform application, frequency cue computation, and normalization, so that all datasets share common preprocessing.
36. As a researcher, I want to use FaceForensics++ (FF++) with JSON split files, so that I can reproduce the standard benchmark.
37. As a researcher, I want to use Celeb-DF as a second dataset, so that I can evaluate cross-dataset generalization.
38. As a researcher, I want the RFAM mode dataset to return 5-tuples (rgb, freq, label, similarity_map, path), so that MPSM supervision works.
39. As a researcher, I want the RFAMxCORE mode dataset to return 3-tuples (rgb, freq, label), so that consistency training works.
40. As a researcher, I want to configure dataset quality levels (c23, c40, raw), so that I can experiment with different compression settings.

### Data Augmentation

41. As a researcher, I want to choose from multiple augmentation strategies (None, RE, RandCrop, RaAug, DFDC_selim), so that I can compare data augmentation effects.
42. As a researcher, I want to use TwoTransform to create two random augmented views of the same image, so that consistency loss can be applied.
43. As a researcher, I want to wrap any augmentation pipeline with TwoTransform via config, so that I don't need separate code paths.

### Training Infrastructure

44. As a researcher, I want to use Adam optimizer with configurable learning rate, so that I can tune training.
45. As a researcher, I want optional AMP (automatic mixed precision) support, so that I can reduce memory usage and speed up training.
46. As a researcher, I want early stopping with configurable patience (default 5 epochs), so that I don't overtrain.
47. As a researcher, I want configurable checkpoint saving (best-only, every N epochs), so that I control disk usage.
48. As a researcher, I want to resume training from a checkpoint, so that I can continue interrupted runs.
49. As a researcher, I want to track experiments with MLflow (params, metrics, checkpoints), so that I can compare runs systematically.
50. As a researcher, I want to log training metrics (loss, acc, AUC, feature_norm) at configurable intervals, so that I can monitor training progress.

### Inference

51. As a researcher, I want to load a saved checkpoint and run inference on a test set, so that I can evaluate model performance.
52. As a researcher, I want inference to support both RFAM and RFAMxCORE forward passes, so that I can evaluate models from either mode.
53. As a researcher, I want inference to output predictions, accuracy, AUC, and TDR metrics, so that I can compare against baselines.
54. As a researcher, I want inference to optionally generate heatmaps from attention maps, so that I can visualize what the model focuses on.

### Evaluation

55. As a researcher, I want to compute accuracy, AUC, and TDR at FPR=0.001 and FPR=0.0001, so that I can report standard metrics.
56. As a researcher, I want to evaluate across all four FF++ manipulation types (DF, F2F, FS, NT), so that I can assess per-method performance.
57. As a researcher, I want cross-dataset evaluation (train on FF++, test on Celeb-DF/DFD), so that I can assess generalization.

### Testing

58. As a developer, I want unit tests for the registry system, so that registration and retrieval work correctly.
59. As a developer, I want unit tests for the RFAM module, so that attention map shapes are correct.
60. As a developer, I want unit tests for the MPSM module, so that similarity map computation is correct.
61. As a developer, I want unit tests for all loss functions, so that loss values are mathematically correct.
62. As a developer, I want unit tests for the frequency cue pipeline, so that DCT filtering works as expected.
63. As a developer, I want unit tests for the transform pipeline, so that augmentations produce correct output shapes.
64. As a developer, I want integration tests that run 1 epoch of RFAM training on synthetic data, so that the full pipeline works end-to-end.
65. As a developer, I want integration tests that run 1 epoch of RFAMxCORE training on synthetic data, so that consistency mode works end-to-end.
66. As a developer, I want integration tests for inference from a saved checkpoint, so that model loading and evaluation work.

### Code Quality

67. As a developer, I want all 14 documented RFAM bugs fixed in the unified project, so that the codebase is production-quality.
68. As a developer, I want no `input()` debug calls in dataset code, so that DataLoader workers don't hang.
69. As a developer, I want no optimizer recreation every N epochs, so that Adam momentum is preserved.
70. As a developer, I want augmentation config to not be silently overridden, so that the specified augmentation is actually used.
71. As a developer, I want DataParallel unwrapping handled correctly, so that model block methods work with multi-GPU.
72. As a developer, I want proper AMP autocast with device argument, so that training works with modern PyTorch.

## Implementation Decisions

### Module Architecture

The project will be organized into these deep modules:

**Registry System** (`registry.py`): A generic `Registry` class that maps string names to classes/functions via decorators. Five registries: BACKBONES, ATTENTIONS, FUSIONS, LOSSES, DATASETS. Each component registers via `@REGISTRY.register("name")`. Deep module — encapsulates registration, lookup, and error handling in a simple interface that rarely changes.

**Config System** (`config.py`): Loads YAML files via OmegaConf, merges with CLI overrides, validates against expected schema. Returns a structured config object. Deep module — encapsulates config loading, merging, and validation.

**Backbone Factory** (`models/backbones/`): Xception with configurable `fc_in_features` and split-block methods (block_1/2/3/4). Timm wrapper that adapts any timm model to expose the same interface. Deep module — encapsulates model construction and weight loading.

**RFAM Attention** (`models/attention/rfam.py`): The RGB-Frequency Attention Module. Takes two feature maps, concatenates channel-wise, applies Conv→BN→ReLU→Conv→Sigmoid, splits into two attention maps. Deep module — 25 lines of code, encapsulates the entire attention mechanism.

**MPSM Fusion** (`models/fusion/mpsm.py`): Multi-scale Patch Similarity Module. Fuses streams, resizes to common spatial dims, partitions into k×k patches, computes cosine similarity matrix. Deep module — encapsulates the entire similarity computation pipeline.

**Concat Fusion** (`models/fusion/concat.py`): Direct resize + concatenate strategy from CORE paper. Simple alternative to MPSM. Deep module — encapsulates the fusion logic.

**Frequency Cue** (`frequency/dct.py`): DCT-based high-pass frequency extraction. Takes RGB image, converts to grayscale, applies 2D DCT, applies triangular high-pass mask, applies inverse DCT. Deep module — encapsulates the entire frequency-domain pipeline.

**Loss Composite** (`losses/composite.py`): Takes a list of (loss_fn, weight) pairs, computes weighted sum. Deep module — encapsulates loss composition and weighting.

**Detector** (`models/detector.py`): Composes backbone + attention + fusion + head into a single model. Handles forward pass logic for both RFAM and RFAMxCORE modes. Deep module — encapsulates the entire model architecture.

**Trainer** (`trainer.py`): Mode-aware training loop. Handles RFAM (MPSM + similarity loss) and RFAMxCORE (consistency loss) modes. Deep module — encapsulates the entire training orchestration.

### Key Interfaces

**Backbone Interface**: All backbones must expose `block_1(x)`, `block_2(x)`, `block_3(x)`, `block_4(x)` methods, plus a standard `forward(x)`.

**Attention Interface**: All attention modules must accept two feature maps `(U_1, U_2)` and return two attention maps `(A_1, A_2)`.

**Fusion Interface**: All fusion strategies must accept a list of `(feature_map, attention_map)` tuples and return either a similarity map (for MPSM) or concatenated features (for concat).

**Loss Interface**: All losses must accept model output and labels, return a scalar tensor.

**Dataset Interface**: All datasets must return either 5-tuples (RFAM mode) or 3-tuples (RFAMxCORE mode), controlled by a `mode` parameter.

### Training Mode Behavior

**RFAM Mode**:
- Dataset returns `(rgb, freq, label, similarity_map, path)`
- Trainer runs dual-stream forward: `block_1(rgb)` + `block_1(freq)` → RFAM → `block_2` → RFAM → `block_3` → RFAM
- MPSM computes similarity map from fused features
- Head classifies flattened similarity map
- Loss = `CE + λ1 * MSE(predicted_sim, GT_sim)`

**RFAMxCORE Mode**:
- TwoTransform creates two augmented views
- Dataset returns `([rgb_v1, rgb_v2], [freq_v1, freq_v2], label)`
- Trainer concatenates views into doubled batch
- Dual-stream forward on all 4 streams (2 views × 2 streams)
- Head classifies concatenated features
- Consistency loss splits features in half and compares view 1 vs view 2
- Loss = `CE + α * ConsistencyLoss(feat_v1, feat_v2)`

### Checkpoint Format

Both modes save checkpoints with the same structure:
```python
{
    'model': state_dict,
    'rfam_low': rfam_low_state,
    'rfam_mid': rfam_mid_state,
    'rfam_high': rfam_high_state,
    'optimizer': optimizer_state,
    'acc': best_accuracy,
    'auc': best_auc,
    'epoch': best_epoch,
    'training_mode': 'rfam' | 'rfam_core',
}
```

### MLflow Integration

- Log all config params at run start
- Log train/test metrics per epoch (loss, acc, AUC, TDR, feature_norm)
- Log best checkpoint as artifact
- Log experiment name, training mode, and model architecture

## Testing Decisions

### What Makes a Good Test

Tests should verify external behavior (input/output shapes, loss values, metric values) rather than implementation details (internal variable names, specific op sequences). Tests should be independent — no test should depend on another test's state. Tests should use small synthetic inputs (random tensors of known shapes) to avoid depending on real data.

### Modules to Be Tested

**Unit Tests**:
- `test_registry.py`: Register, retrieve, list, error on unknown name
- `test_rfam.py`: Forward pass shape validation for various input sizes
- `test_mpsm.py`: Similarity map shape, patch partitioning, cosine similarity range [0,1]
- `test_losses.py`: CE loss with weights, consistency Cos/L1/L2 values, similarity MSE, composite loss weighting
- `test_frequency.py`: DCT pipeline output shape, high-pass filter effect, round-trip consistency
- `test_transforms.py`: TwoTransform produces two views, all augmentation strategies produce correct output shapes

**Integration Tests**:
- `test_rfam_training.py`: 1 epoch of RFAM mode training on synthetic data, verify loss decreases
- `test_rfam_core_training.py`: 1 epoch of RFAMxCORE mode training on synthetic data, verify loss decreases
- `test_inference.py`: Load checkpoint, run inference, verify output shapes and metric computation

### Prior Art

The existing codebase has no formal tests. The `test_dataloader.py` files in RFAMxCORE and RFAMxCORE_RGBONLY are manual debug scripts that verify data ranges. The new test suite will be built from scratch using pytest.

## Out of Scope

- Wavelet-based frequency extraction (experimental code from RFAM, never used in main pipeline)
- `mymodel.py` custom lightweight CNN (dead code, never imported)
- CometML experiment tracking (replaced by MLflow)
- DFDC, DFFD, DFDCP dataset loaders (broken in RFAM, not used in recent versions)
- Separated similarity map variant (`separated_sim_map/` directory)
- Distributed training beyond DataParallel
- Video-level inference (frame-level only)
- Model pruning or quantization
- Deployment/serving infrastructure

## Further Notes

### Paper References

The implementation is based on two academic papers:

1. **RFAM paper**: "Local Relation Learning for Face Forgery Detection" (AAAI 2021) — proposes the dual-stream architecture with RFAM attention and MPSM similarity learning.

2. **CORE paper**: "Consistent Representation Learning for Face Forgery Detection" (2022) — proposes explicit consistency regularization via cosine similarity loss between augmented views.

The unified project combines both approaches: RFAM mode implements the original paper, RFAMxCORE mode replaces MPSM with CORE's consistency loss.

### Domain Glossary

| Term | Meaning |
|------|---------|
| RFAM | RGB-Frequency Attention Module |
| MPSM | Multi-scale Patch Similarity Module |
| Frequency-Aware Cue | DCT high-pass filtered image |
| Dual-stream | RGB + Frequency parallel feature paths |
| U1_low/mid/high | RGB stream features at Xception blocks |
| U2_low/mid/high | Frequency stream features at Xception blocks |
| A1/A2 attention maps | Sigmoid outputs weighting each stream |
| Similarity Map | k×k patch cosine similarity matrix |
| Consistency Loss | Regularization between two augmented views |
| TwoTransform | Creates two random augmented views |

### Bugs to Fix

14 bugs documented in `RFAM/docs/PRD-bug-fixes-model-learning.md`, all fixed in the unified project through clean architecture.
