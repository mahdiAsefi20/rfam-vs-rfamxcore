# Issue 17: DFDC_selim Official CORE Pipeline

## Parent

PRD: [prd-13-rfam-core-mode-fidelity.md](./prd-13-rfam-core-mode-fidelity.md) — User Stories 2, 3, 9

## Type

AFK

## Blocked by

None - can start immediately

## What to build

Replace the torchvision approximation of `DFDC_selim` with the official CORE `transform.py` albumentations pipeline. The current implementation (Resize, RandomHorizontalFlip, ColorJitter, RandomGrayscale, RandomAffine, ToTensor, Normalize) lacks the JPEG compression, noise, and blur that decorrelate the two views — without them the consistency loss is trivially satisfied at initialization (measured view cosine ≈ 0.94-0.99).

Dependency note: albumentations is NOT yet a dependency of this repo (the PRD's "already a dependency" refers to the sibling RFAMxCORE repo) — add `albumentations` to `pyproject.toml` dependencies and confirm it installs.

Target pipeline (`transforms/augmentations.py`), exactly as in the official CORE `transform.py`:

```
ImageCompression(quality_lower=60, quality_upper=100, p=0.5)
GaussNoise(p=0.1)
GaussianBlur(blur_limit=3, p=0.05)
HorizontalFlip()
OneOf(LongestMaxSize(299, INTER_CUBIC / INTER_AREA / INTER_LINEAR))
PadIfNeeded(299, 299)
OneOf(RandomBrightnessContrast, FancyPCA, HueSaturationValue, p=0.7)
ToGray(p=0.2)
ShiftScaleRotate(shift=0.1, scale=0.2, rotate=10, p=0.5)
Normalize(imagenet)
ToTensorV2()
```

Wrap the albumentations callable so `TwoTransform` still receives ONE callable (the existing `transforms.Compose` wrapper pattern is preserved for compatibility). Other augmentation names (`None`, `RE`, `RandCrop`, `RaAug`) are unchanged; `RE`/`RaAug` remain valid CORE-compatible options via config.

## Acceptance criteria

- [ ] `albumentations` added to `pyproject.toml` dependencies and importable in the environment
- [ ] `DFDC_selim` pipeline matches the official CORE transform.py list above (all stages present with the specified p-values and parameters)
- [ ] Output shape `[3, 299, 299]`, float dtype, ImageNet-normalized range
- [ ] Two draws on the same image produce decorrelated views in a pretrained feature space (cosine < 0.95 on a fixed seed set; use a PRETRAINED extractor — the repo's Xception backbone downloads weights via model_zoo, or torchvision's pretrained xception; a random-init net is not acceptable)
- [ ] JPEG compression path is exercised: seeded pipeline output on a synthetic flat image differs from the no-compression path
- [ ] `TwoTransform` still works end-to-end with the wrapped pipeline; `rfam_core` 1-epoch integration smoke passes

## Relevant source

- PRD Implementation Decisions: `docs/issues/prd-13-rfam-core-mode-fidelity.md` §DFDC_selim augmentation
- Ground truth: official CORE repo `src/transform.py` (DFDC_selim pipeline)
