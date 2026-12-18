# Architecture

This repository implements a configurable dual-stream face-forgery detector. The same codebase
supports two training objectives — **RFAM** and **RFAMxCORE** — selected by
`training_mode` in a YAML configuration.

See the diagram at [`method_arch.svg`](../method_arch.svg) (also
[`method_arch.html`](../method_arch.html)) and the editable
[`docs/architecture_rfam_core.drawio`](architecture_rfam_core.drawio).

## Data flow

1. **Input preprocessing** (`src/datasets/`, `src/transforms/`): a face crop is augmented into one
   view (validation/inference) or two independent views (`augmentation.two_transform: true`).
   `TwoTransform` wraps any augmentation pipeline and is mandatory for `rfam_core` mode.
2. **Frequency cue** (`src/frequency/dct.py`): a DCT high-pass filter (`alpha`, default 0.33) is
   applied to the pre-normalization `[0, 1]` image and returned as a 3-channel map. The default
   path half-wave rectifies the residual; `frequency.signed: true` preserves signed high-frequency
   energy and supports train-split standardization (`src/frequency/stats.py`).
3. **Backbone** (`src/models/backbones/xception.py`, optional `timm_backbone.py`): shared Xception
   trunk produces features at three scales for both the RGB and frequency streams. Dual batch-norm
   (`dual_bn.py`) is available per stream.
4. **Attention** (`src/models/attention/rfam.py`): RFAM gate blocks attend jointly to both streams
   at low, mid, and high scales; each outputs RGB and frequency attention maps (A1, A2).
5. **Fusion** (`src/models/fusion/`):
   - `concat` (`concat.py`) — global-average-pool each stream and concatenate (RFAMxCORE default).
   - `mpsm` (`mpsm.py`) — multiscale patch-similarity module producing similarity maps for RFAM
     mode and its supervised similarity target.
6. **Detector** (`src/models/detector.py`): `forward_rfam` and `forward_rfam_core` implement the
   two modes, including paired-view handling for consistency training.
7. **Losses** (`src/losses/`): `LossComposite` sums weighted registered losses.
   - Classification: `ce` (weighted cross-entropy), `focal`.
   - Consistency (RFAMxCORE): `consistency_cos`, `consistency_l1`, `consistency_l2`,
     `consistency_vicreg`, configurable feature scope (`high`, `mid`, `full`, `staged`).
   - RFAM supervision: `similarity_mse` for predicted vs. target similarity maps.
8. **Training** (`src/trainer/`): `RFAMTrainer` and `RFAMxCORETrainer` share utilities in
   `trainer/common.py` (metrics, early stopping, seeded stratified batch sampling); optional EMA
   weights live in `trainer/ema.py`. `src/train.py` orchestrates data, optimizer, LR warmup,
   AMP, validation, checkpointing (accuracy/AUC based), resumption, and optional MLflow logging.
9. **Evaluation and inference** (`src/evaluation/`, `src/evaluate.py`, `src/inference.py`):
   frame- and video-level ROC-AUC/EER/accuracy metrics, video-clustered bootstrap intervals,
   per-manipulation breakdowns, and attention heatmaps.

## Registries and configuration

`src/registry.py` defines `Registry` instances used to resolve component names from YAML configs:

| Registry | Registered names | Source |
|---|---|---|
| `BACKBONES` | `xception`, `timm` | `src/models/backbones/` |
| `FUSIONS` | `concat`, `mpsm` | `src/models/fusion/` |
| `LOSSES` | `ce`, `focal`, `consistency_cos`, `consistency_l1`, `consistency_l2`, `consistency_vicreg`, `similarity_mse` | `src/losses/` |
| `DATASETS` | `base`, `ffpp`, `celebdf` | `src/datasets/` |

Loading happens through `src/config.py::load_config` (OmegaConf, with dotlist CLI overrides).
`validate_config` enforces required fields and rejects incompatible recipes at startup — for
example, `rfam_core` requires `augmentation.two_transform=true`, and classification weights must
be neutral when stratified sampling plus dataset balancing are active.

## Entry points

| Script | Role |
|---|---|
| `src/train.py` | Training and validation (`--config`, optional `--resume`, dotlist overrides) |
| `src/inference.py` | Frame predictions, per-video scores, optional attention heatmaps |
| `src/evaluate.py` | FF++ validation / LOMO hold-out / Celeb-DF evaluation reports with bootstrap |
| `diagnose.py` | Diagnostic checks for prediction bias and feature collapse |
| `prep_celebdf.py`, `prep_celebdf_testsplit.py`, `prep_no_mask.py` | Dataset preprocessing helpers |
| `scripts/compare_holdout_runs.py` | Paired video-clustered bootstrap comparison of two reports |
| `scripts/amp_probe.py` | AMP timing/VRAM probe |

The top-level `train.py` is a deprecated wrapper kept for backward compatibility; use
`src/train.py`.

## Tests

`tests/unit/` covers config validation, registries, model components, losses, datasets,
augmentation ordering, metrics, checkpointing, and evaluation helpers. `tests/integration/`
contains smoke tests for training and inference. Test settings live in `pyproject.toml`
(`pythonpath = ["src"]`).
