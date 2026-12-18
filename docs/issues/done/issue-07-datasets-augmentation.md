# Issue 7: Datasets + Augmentation

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 35-43

## Type

AFK

## Blocked by

Issue 4 (Frequency Cue Pipeline)

## What to build

Base dataset class, two concrete datasets (FF++, Celeb-DF), and augmentation pipeline with TwoTransform.

### BaseDataset (`datasets/base_dataset.py`)

Based on `RFAM/src/datasets/base_dataset.py` and `RFAMxCORE/src/datasets/base_dataset.py`.

```python
class BaseDataset(Dataset):
    def __init__(self, root, split_json, transform=None, freq_cue=None,
                 mode="rfam", quality="c23"):
        """
        Args:
            root: path to dataset root
            split_json: path to JSON file with train/val/test splits
            transform: augmentation transform pipeline
            freq_cue: FrequencyCue instance for DCT filtering
            mode: "rfam" (returns 5-tuples) or "rfam_core" (returns 3-tuples)
            quality: compression level "c23", "c40", or "raw"
        """
        pass

    def __getitem__(self, idx):
        """
        RFAM mode returns: (rgb, freq, label, similarity_map, path)
        RFAMxCORE mode returns: (rgb, freq, label)

        No input() debug calls (bug #3 fix).
        No hardcoded paths.
        """
        pass
```

**Key behaviors:**
- Loads images from disk, applies transforms, computes frequency cue
- RFAM mode: also loads/generates ground-truth similarity map from paired images
- RFAMxCORE mode: simpler 3-tuple return
- Paired-image lookup fails gracefully with clear error message (bug #11 fix)
- No `input()` calls that freeze DataLoader workers (bug #3 fix)

**Registration:** `@DATASETS.register("base")`

### FFppDataset (`datasets/ff.py`)

Based on `RFAM/src/datasets/ff.py` and `RFAMxCORE/src/datasets/ff.py`.

```python
class FFppDataset(BaseDataset):
    def __init__(self, root, split_json, transform=None, freq_cue=None,
                 mode="rfam", quality="c23", manipulation="all"):
        """
        Args:
            manipulation: "all", "DF", "F2F", "FS", or "NT"
        """
        pass
```

**Key behaviors:**
- Uses JSON split files for train/val/test splits
- Supports all four manipulation types: DeepFakes (DF), Face2Face (F2F), FaceSwap (FS), NeuralTextures (NT)
- Uses `set` for O(1) fake-image membership check (bug #12 fix)
- Quality levels: c23 (low compression), c40 (high compression), raw (no compression)

**Registration:** `@DATASETS.register("ffpp")`

### CelebDFDataset (`datasets/celeb_df.py`)

```python
class CelebDFDataset(BaseDataset):
    def __init__(self, root, split_json=None, transform=None, freq_cue=None,
                 mode="rfam", quality="c23"):
        pass
```

**Key behaviors:**
- Loads Celeb-DF dataset for cross-dataset evaluation
- Handles its own directory structure (different from FF++)
- Properly calls parent constructor with correct parameters (bug #4 fix)

**Registration:** `@DATASETS.register("celebdf")`

### Augmentation Pipeline (`transforms/augmentations.py`)

Based on `RFAM/src/transform.py` (116 lines) and `RFAMxCORE/src/transform.py` (109 lines).

```python
def get_augmentation(name, image_size=299):
    """
    Args:
        name: "None", "RE", "RandCrop", "RaAug", "DFDC_selim"
        image_size: output image size (default 299 for Xception)
    Returns:
        transform: torchvision transform pipeline
    """
    pass
```

**Available augmentations:**
- `None` — just ToTensor + Normalize
- `RE` — RandomErasing
- `RandCrop` — RandomCrop + RandomHorizontalFlip
- `RaAug` — Randaugment (from timm or custom)
- `DFDC_selim` — Selim's DFDC augmentation pipeline

**Key detail:** When augmentation is "None", still apply ToTensor + Normalize (bug from RFAMxCORE where "None" skips ToTensor entirely).

**Augmentation config is NOT silently overridden** (bug #6 fix). The user's `--aug-name` is respected.

### TwoTransform (`transforms/two_transform.py`)

```python
class TwoTransform:
    def __init__(self, transform):
        """
        Wraps any augmentation to create two random views of the same image.

        Args:
            transform: base augmentation pipeline
        """
        self.transform = transform

    def __call__(self, x):
        """
        Returns: (view1, view2) — two independently augmented versions of x
        """
        return self.transform(x), self.transform(x)
```

Enabled via config: `augmentation.two_transform: true`. Used in RFAMxCORE mode for consistency loss.

### Dataset Mode Compatibility

| Dataset | RFAM mode | RFAMxCORE mode | TwoTransform |
|---------|-----------|----------------|--------------|
| FFpp | 5-tuple with GT sim map | 3-tuple | Optional |
| Celeb-DF | 5-tuple with GT sim map | 3-tuple | Optional |

### Project Structure

```
src/datasets/
├── __init__.py
├── base_dataset.py
├── ff.py
└── celeb_df.py
src/transforms/
├── __init__.py
├── augmentations.py
└── two_transform.py
```

## Acceptance criteria

- [ ] BaseDataset handles image loading, transforms, frequency cue, normalization
- [ ] RFAM mode returns 5-tuples `(rgb, freq, label, similarity_map, path)`
- [ ] RFAMxCORE mode returns 3-tuples `(rgb, freq, label)`
- [ ] FFppDataset loads from JSON split files, supports all 4 manipulation types
- [ ] FFppDataset uses `set` for O(1) membership check
- [ ] CelebDFDataset loads Celeb-DF data with correct constructor
- [ ] All datasets registered in `DATASETS` registry
- [ ] TwoTransform produces two independently augmented views
- [ ] Augmentation strategy selectable via config, NOT silently overridden
- [ ] "None" augmentation still applies ToTensor + Normalize
- [ ] No `input()` calls in any dataset code
- [ ] Paired-image lookup fails gracefully with clear error message
- [ ] Unit tests: output shapes for both modes, TwoTransform produces two views, all augmentation strategies produce correct shapes, FF++ quality levels

## Relevant source

- `RFAM/src/datasets/base_dataset.py` — 5-tuple dataset with GT similarity map generation
- `RFAM/src/datasets/ff.py` — FFpp with glob-based loading, list membership (O(n))
- `RFAMxCORE/src/datasets/base_dataset.py` — 3-tuple dataset
- `RFAMxCORE/src/datasets/ff.py` — FFpp with JSON split files
- `RFAM/src/transform.py` — augmentation definitions (None, RE, RandCrop, RaAug, DFDC_selim)
- `RFAMxCORE/src/transform.py` — augmentation definitions (no ToTensor in "None" mode — a bug)
