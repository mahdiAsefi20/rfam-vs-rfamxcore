# Issue 1: Registry + Config System

## Parent

PRD: [PRD-unified-modular-project.md](../PRD-unified-modular-project.md) — User Stories 1-8

## Type

AFK

## Blocked by

None — can start immediately

## What to build

A generic `Registry` class and a YAML-based config system using OmegaConf. These are the two foundational pillars every other module depends on.

### Registry System (`registry.py`)

A `Registry` class that maps string names to classes/functions via decorators. Five registry instances:

- `BACKBONES` — for Xception, timm models
- `ATTENTIONS` — for RFAM, future attention modules
- `FUSIONS` — for MPSM, Concat
- `LOSSES` — for CE, similarity MSE, consistency losses
- `DATASETS` — for FF++, Celeb-DF

Each component registers via `@REGISTRY.register("name")`. The registry provides:

- `register(name)` — decorator that binds a name to a class/function
- `get(name)` — lookup by name, raises `KeyError` with available names if not found
- `list()` — returns all registered names
- Duplicate registration raises `ValueError` with the conflicting name

### Config System (`config.py`)

Loads YAML configuration files via OmegaConf, merges with CLI overrides, and validates at startup.

**Config file structure** (example `configs/rfam.yaml`):

```yaml
training_mode: rfam          # "rfam" or "rfam_core"
backbone:
  name: xception
  fc_in_features: 625        # 625 for RFAM, 3504 for RFAMxCORE
attention:
  name: rfam
  num_scales: 3              # low/mid/high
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
  root: /path/to/FF++
  quality: c23
  split_json: /path/to/split.json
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
mlflow:
  experiment_name: rfam_baseline
```

**CLI overrides** via dotlist: `python train.py --config configs/rfam.yaml training.lr=0.0001 training.batch_size=8`

**Validation** at startup:
- Unknown config keys raise errors
- Missing required fields raise errors with clear messages
- Type mismatches are caught by OmegaConf's structured configs

### Project Structure

```
face-forgery-detection/
├── configs/
│   ├── rfam.yaml
│   └── rfam_core.yaml
└── src/
    ├── __init__.py
    ├── registry.py
    └── config.py
```

## Acceptance criteria

- [ ] `Registry` class supports `register(name)` decorator, `get(name)` lookup, `list()` enumeration
- [ ] Five registry instances: `BACKBONES`, `ATTENTIONS`, `FUSIONS`, `LOSSES`, `DATASETS`
- [ ] Registering a duplicate name raises `ValueError` with the conflicting name
- [ ] Looking up an unknown name raises `KeyError` with available names listed
- [ ] Config loads YAML via OmegaConf, merges CLI dotlist overrides
- [ ] Config validates at startup — missing required fields raise clear errors
- [ ] Two example configs created: `configs/rfam.yaml` and `configs/rfam_core.yaml`
- [ ] Unit tests pass: register, retrieve, list, error on unknown name, config load + override + validation

## Relevant source (existing implementations)

- `RFAM/src/main.py` — lines 28-35: CometML config, argparse setup (reference for config structure)
- `RFAMxCORE/src/main.py` — lines 20-30: argparse setup (reference for config structure)
- `RFAMxCORE_RGBONLY/src/main.py` — lines 20-35: MLflow + argparse (reference for MLflow config)
