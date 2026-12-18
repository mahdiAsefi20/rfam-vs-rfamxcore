# Research status (English summary)

This page summarizes the thesis experiments recorded in
[`docs/research/phase-c-status-fa.html`](research/phase-c-status-fa.html) (Persian, 12 December
2026), [`docs/research/phase-c-plan.md`](research/phase-c-plan.md), and
[`docs/research/celebdf-minimal-change.md`](research/celebdf-minimal-change.md). Numbers are
reported as in those source documents; consult them for full protocols and disclosures.

## Protocol

- **In-domain benchmark:** FaceForensics++ c23, frame-level and video-level AUC.
- **Cross-dataset benchmark:** Celeb-DF v2 test (518 videos, 20,116 frames), used for reporting
  only; pre-registered rules forbid checkpoint/threshold/weight selection on Celeb-DF.
- **Generalization probes:** leave-one-manipulation-out (LOMO) folds holding out DF or NT.
- **Statistics:** paired comparisons use a video-clustered bootstrap (resampling the 518
  Celeb-DF videos or 560 held-out-fold videos), frame AUC primary.
- **Balancing:** stratified sampler plus dataset balance; classification weights neutral (1, 1).

## Current headline result

| Model | FF++ val AUC | Celeb-DF v2 frame AUC | Celeb-DF v2 video AUC |
|---|---:|---:|---:|
| Full-data run + frequency fix, epoch 13 (val-selected) | 0.9886 | **0.7576** [0.7273, 0.7860] | **0.8314** [0.7922, 0.8671] |
| Legacy best checkpoint (epoch 20) | 0.978 | 0.7287 [0.6972, 0.7584] | 0.8055 [0.7639, 0.8419] |
| Legacy final checkpoint | 0.982 | 0.7160 | 0.7928 |

Paired deltas of the full-data epoch-13 model:

- vs legacy best: frame **+0.0289** [+0.0057, +0.0530], video **+0.0259** [-0.0045, +0.0578]
- vs legacy final: frame **+0.0416** [+0.0161, +0.0693], video **+0.0386** [+0.0036, +0.0731]

The gain is significant at frame level against the legacy best, but **not** at video level
(interval includes zero). Single seed; exploratory reads of Celeb-DF were made during model
development and are disclosed in the source report.

## Experiments and verdicts

| # | Experiment | Key result | Verdict |
|---|---|---|---|
| 1 | Phase A, DF held-out fold | Held-out DF frame 0.8886 / video 0.9387 | Positive |
| 2 | Phase A, NT held-out fold | 0.6783 frame / 0.7009 video; weak transfer | Negative |
| 3 | Phase B frequency-fix bundle | No stable gain at matched epoch (−0.0211 frame at epoch 5, +0.005 at epoch 10) | Neutral |
| 4 | Phase B EMA weights | Hurt transfer on two targets (Celeb-DF ≈ −0.035 frame / −0.045 video; NT fold ≈ −0.014 frame) | Negative |
| 5 | Full-data model + frequency fix | Epoch 13: Celeb-DF 0.7576 frame / 0.8314 video; see above | Positive (frame) / inconclusive (video) |
| 6 | C0.1 attention gates | Frequency mean gate 0.310 vs legacy 0.196; D1 threshold 0.30 passed narrowly | Limited positive |
| 7 | C0.1 effective-rank metric | Control with random weights showed the metric tracks anisotropy, not learned collapse | Invalidated |
| 8 | C0.2 val-AUC vs Celeb-DF ranks | Spearman ρ = +0.214 (p = 0.62) over 8 checkpoints; ρ = −1.0 on NT fold | D2 failed: val-AUC selection not defensible |
| 9 | C0.3 global seeding | Seed stored in config and checkpoint; older runs were unseeded (disclosed) | Positive (tooling) |
| 10 | C0.4 plateau checkpoint averaging | NT fold: 0.6995 frame / 0.7183 video; +0.0213 frame [+0.0041, +0.0384] vs val-selected | Partial positive (frame only) |
| 11 | C1 VICReg-style consistency | NT epoch 5: +0.0016 frame / +0.0058 video (n.s., D3 failed); Celeb-DF dropped to 0.5590 / 0.5663 (−0.0661 frame / −0.0917 video) | Negative |

## Not yet run / open items

- **C2** final two-seed model under the frequency recipe with cosine consistency, EMA off, and the
  plateau-averaging rule (the pre-registered final run).
- **C3** remaining LOMO folds (FS, F2F) and four-fold mean.
- **C5** final single Celeb-DF read, after C2 is locked.
- **C4** second benchmark (DFDC-P or DFD); loaders/frame extraction for those datasets are not in
  this repository.
- Frequency-bundle component ablations were deliberately deferred until the recipe shows a gain.
- [`docs/research/celebdf-minimal-change.md`](research/celebdf-minimal-change.md) documents the
  finding that the cosine consistency term is numerically inert with `levels: high`
  (≈3e-6 loss) and proposes testing `levels: full` next; that analysis postdates the status report
  and is not yet a completed experiment.

## Disclosures

- **Multiple Celeb-DF reads:** nine reads were made on frequency-fixed models (eight epoch reads
  for the full-data model, 0.7317–0.7576 frame AUC, plus the C1 read). Final claims are intended to
  rest on one pre-registered read; no checkpoint, epoch budget, or loss weight was chosen based on
  these reads.
- **Seed and AMP:** runs before C0.3 had no global training seed and are not bit-reproducible.
  Comparisons in the report used AMP while legacy runs were fp32; weights, EMA, validation, and
  AUC computations stayed fp32. This is a disclosed confound.
- **Data:** checkpoints, datasets, MLflow runs, and outputs are local artifacts and are not
  distributed with this repository.
