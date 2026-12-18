# Face Forgery Detection: RFAM vs RFAMxCORE

[![CI](https://github.com/mahdiAsefi20/rfam-vs-rfamxcore/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahdiAsefi20/rfam-vs-rfamxcore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

A modular PyTorch research codebase for face forgery detection with a dual-stream
(RGB + DCT frequency) Xception backbone. It implements two trainable variants behind one
registry-and-YAML configuration system:

- **RFAM** — multiscale patch-similarity module (MPSM) with similarity-map supervision.
- **RFAMxCORE** — concatenation fusion with cross-view cosine consistency regularization.

The repository accompanies a master's thesis on cross-dataset generalization of face-forgery
detectors. Everything is driven by configuration files: backbones, fusion heads, losses,
datasets, augmentations, and training schedules can be swapped or ablated without editing
model code.

## Results at a glance

FaceForensics++ (c23) → Celeb-DF v2 cross-dataset evaluation. AUCs are percentages; brackets are
95% video-clustered bootstrap intervals.

| Model | FF++ val AUC | Celeb-DF v2 frame AUC | Celeb-DF v2 video AUC |
|---|---:|---:|---:|
| Full-data run + frequency fix (epoch 13) | 0.9886 | **0.7576** [0.7273, 0.7860] | **0.8314** [0.7922, 0.8671] |
| Legacy best checkpoint (epoch 20) | 0.978 | 0.7287 [0.6972, 0.7584] | 0.8055 [0.7639, 0.8419] |
| Legacy final checkpoint | 0.982 | 0.7160 | 0.7928 |

Against the legacy best checkpoint, the full-data run gains **+2.89 frame AUC**
(95% CI [0.57, 5.30]) and **+2.59 video AUC** (95% CI [-0.45, 5.78], not significant).

> **Read the caveats before quoting these numbers.** This is a single-seed, exploratory result
> on FF++ c23 → Celeb-DF v2 (518 videos, 20,116 frames). The checkpoint was selected on in-domain
> validation, which the thesis later showed to be an unreliable selector. Protocol, negative
> results, and open items are documented in [docs/RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md).

## Architecture

![Dual-stream RFAMxCORE architecture](method_arch.svg)

Two augmented views pass through a shared Xception backbone as RGB and DCT high-pass frequency
streams. RFAM attention gates mix the streams at three scales; fusion (`concat` or `mpsm`) feeds
the classifier (and, in RFAM mode, the similarity-matrix head). Training uses either similarity-map
supervision (RFAM) or cross-view consistency regularization (RFAMxCORE). See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the editable diagram
[docs/architecture_rfam_core.drawio](docs/architecture_rfam_core.drawio).

## Repository layout

```text
.
├── configs/                  YAML experiment configurations
├── docs/                     Architecture, research notes, PRD, issue records
│   └── research/             Protocols, probes, and thesis analyses
├── legacy/                   Early RFAM / RFAMxCORE prototypes (archived, unmaintained)
├── scripts/                  Hold-out comparison and profiling helpers
├── src/                      Main implementation
│   ├── datasets/             FF++ and Celeb-DF dataset loaders
│   ├── evaluation/           Metrics and evaluation harness
│   ├── frequency/            DCT frequency cue and feature statistics
│   ├── losses/               CE, focal, consistency, similarity losses
│   ├── models/               Detector, Xception/timm backbones, RFAM attention, fusion
│   ├── trainer/              RFAM and RFAMxCORE training loops, EMA, sampling
│   ├── transforms/           Augmentations, DFDC_selim, TwoTransform
│   ├── visualization/        Attention heatmaps
│   ├── config.py             OmegaConf loading and validation
│   ├── registry.py           Component registries
│   ├── train.py              Training entry point
│   ├── inference.py          Inference / heatmap entry point
│   └── evaluate.py           Evaluation entry point
├── tests/                    441 unit and integration tests
├── prep_*.py                 Dataset preprocessing scripts (FF++, Celeb-DF)
├── diagnose.py               Model diagnostics script
├── method_arch.svg/.html     Method architecture figure
└── pyproject.toml            Packaging, dependencies, pytest/ruff/mypy settings
```

## Quick start

Requirements: Python 3.9+ and PyTorch ≥ 2.0 (a CUDA GPU is recommended for training). Datasets
are **not** included: you need preprocessed FF++ and/or Celeb-DF frames and split JSON files.
The example configs use local placeholder paths under `dataset.root`, `split_json`, and
`val_split_json`; edit them for your setup. `prep_*.py` scripts sketch the MTCNN-based frame
extraction pipeline and need the optional preprocessing dependencies
(`pip install -e ".[preprocess]"`), including `facenet-pytorch`.

```bash
git clone https://github.com/mahdiAsefi20/rfam-vs-rfamxcore.git
cd rfam-vs-rfamxcore
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Train (edit dataset paths in the YAML first). Any config key can be overridden on the CLI.
PYTHONPATH=src python src/train.py --config configs/rfam_core.yaml training.epochs=1

# Resume from a checkpoint
PYTHONPATH=src python src/train.py --config configs/rfam_core.yaml \
    --resume checkpoints/rfam_core/last.pth

# Inference / attention heatmaps
PYTHONPATH=src python src/inference.py \
    --checkpoint checkpoints/best.pth \
    --data-root /path/to/ffpp \
    --split-json /path/to/split/test.json \
    --output-dir outputs/infer --device cuda

# Evaluation report (FF++ validation and/or Celeb-DF)
PYTHONPATH=src python src/evaluate.py \
    --checkpoint checkpoints/best.pth \
    --output outputs/report.json \
    --ffpp-root /path/to/ffpp --celebdf-root /path/to/celebdf
```

Run the test suite and type checker from the repository root:

```bash
pytest
mypy src
```

Tests run on CPU by default. Two tests in `tests/unit/test_auc_checkpointing.py` explicitly
construct CUDA tensors and therefore require a GPU-enabled PyTorch build; CI deselects those two
on CPU runners. The remaining suite passes on CPU.

## Configurations

| Config | Purpose |
|---|---|
| `configs/rfam.yaml` | RFAM mode: MPSM fusion + similarity-map supervision |
| `configs/rfam_core.yaml` | RFAMxCORE mode: concat fusion + cosine consistency |
| `configs/rfam_core_focal_gpu.yaml` | RFAMxCORE with focal loss, tuned for a 12 GB GPU |
| `configs/rfam_core_freq_ema.yaml` | Signed frequency fix with EMA |
| `configs/rfam_core_freq_mpsm.yaml` | Frequency fix with MPSM fusion |
| `configs/rfam_core_freq_vicreg.yaml` | VICReg-style consistency ablation |
| `configs/rfam_core_lomo.yaml` | Leave-one-manipulation-out (LOMO) protocol |
| `configs/rfam_core_full.yaml` | Full-data frequency-fixed run |

`src/config.py::validate_config` fails fast on incompatible combinations (for example, RFAMxCORE
without `augmentation.two_transform: true`).

## Research and thesis artifacts

- [docs/RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md) — English summary of the protocol, results,
  negative results, and open items.
- [docs/research/phase-c-plan.md](docs/research/phase-c-plan.md) — pre-registered Phase C plan and
  decision thresholds.
- [docs/research/celebdf-minimal-change.md](docs/research/celebdf-minimal-change.md) — analysis of
  the consistency term and the cross-dataset gap.
- [docs/research/mpsm-preregistration.md](docs/research/mpsm-preregistration.md) — MPSM
  pre-registration notes.
- [docs/PRD-unified-modular-project.md](docs/PRD-unified-modular-project.md) — product
  requirements for the unified modular rewrite.
- [report_rfam_core_audit_fa.html](report_rfam_core_audit_fa.html) and
  [docs/research/phase-c-status-fa.html](docs/research/phase-c-status-fa.html) — Persian thesis
  audit/status reports retained as primary artifacts.

The early prototype implementations are archived under [legacy/](legacy/) for provenance and are
not used by the current codebase.

## Data and checkpoints

Datasets and trained weights are not redistributed in git. Checkpoints, MLflow runs, outputs, and
logs are large local artifacts and are ignored by git; place checkpoints under `checkpoints/` as
referenced by the configs and command examples above.

## Citation

If you use this code or the accompanying results, please cite the repository using
[CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button). BibTeX:

```bibtex
@software{asefi_face_forgery_detection,
  author  = {Asefi, Mahdi},
  title   = {Face Forgery Detection: RFAM vs RFAMxCORE},
  year    = {2026},
  url     = {https://github.com/mahdiAsefi20/rfam-vs-rfamxcore},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
