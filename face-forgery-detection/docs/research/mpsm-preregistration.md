# MPSM pre-registration (roadmap opportunity 7 / backlog E10)

Status: pre-registered before launch, 2026-12-15. No MPSM training run has been
started. This experiment follows the Phase C protocol rules in
`docs/research/phase-c-plan.md`: development decisions use FF++/LOMO only,
Celeb-DF is reporting-only, batch size stays 10, and all compared runs use AMP.

## 1. Why this run

The frequency-revived model fixed the input stream and raised transfer, but
the consistency term is dead (`consistency_cos = 0.0000` from epoch 7) and
C1's VICReg replacement failed D3 and regressed on Celeb-DF. Opportunity 7 is
the cheapest unblocked architectural signal still untested: restore the RFAM
MPSM head and local patch-similarity supervision (`L_sim`) on the `rfam_core`
recipe. The roadmap's E10 separator asks for the held-out fold AUC and the mean
mid-level gate as the mechanism signature, with Celeb-DF only after the
hold-out decision.

Implementation checked before launch:

- `MPSM` is wired into `Detector.forward_rfam_core` for both single-view
  evaluation and doubled-view training; the linear head consumes the flattened
  `[B, k*k, k*k]` map, and mid/high pooled level features stay available for
  the existing consistency term.
- `BaseDataset`/`FFppDataset` can return an augmentation-aligned similarity
  target when `return_similarity=True`: real samples return the all-ones target
  without loading a pair frame; fake samples load the real source frame, resize
  it to the forged frame and replay the exact albumentations draw
  (`A.ReplayCompose`) before building the mask with the existing threshold
  0.15 and `make_similarity_map(k=5)`.
- `RFAMxCORETrainer` passes the view-major doubled similarity target to the
  loss (`[B, V, k, k] -> [V*B, k, k]`), preserving the old 3-tuple batch
  contract when no target is present.
- CPU throughput probe on real FF++ fake/source pairs: isolated mask+similarity
  cost 0.53 ms/pair; full fake item with disk reads, pair resize, two-view
  augmentation replay, signed frequency cue, mask and similarity target was
  44 to 47 ms/item on one process (first and cached pass). With 4 data workers
  and a ~55 to 61 minute GPU epoch, the added CPU cost is hidden and should not
  shift the epoch wall clock; the unmeasured GPU overhead of the 625-way MPSM
  head is expected to be modest.

## 2. Configuration

New config `configs/rfam_core_freq_mpsm.yaml`, identical to
`configs/rfam_core_freq_ema.yaml`'s frequency-revived recipe except:

- `fusion.name: mpsm`, `fusion.patch_size: 5`;
- loss adds `similarity_mse` with `weight: 5.0` (half the legacy `rfam.yaml`
  weight 10.0, because the frequency features are already standardised and the
  reference weight was never tuned on `rfam_core`);
- `consistency_cos` stays at its existing `weight: 2.0`, `levels: high`;
- `training.epochs: 12`, `seed: 0`, `ema_decay: 0`,
  `selection_metric: val_auc`;
- `training.checkpoint_dir: checkpoints/mpsm_NT/`,
  `mlflow.experiment_name: mpsm_NT`;
- the decision run is the NT LOMO fold via
  `dataset.holdout_manipulation=NT`.

Launch (only after the project owner starts it):

```bash
tmux new-session -d -s mpsm_NT "cd $PWD && PYTHONPATH=src \
  /home/mahdi/miniconda3/envs/rfam/bin/python -u src/train.py \
  --config configs/rfam_core_freq_mpsm.yaml \
  dataset.holdout_manipulation=NT \
  training.checkpoint_dir=checkpoints/mpsm_NT/ \
  mlflow.experiment_name=mpsm_NT 2>&1 | tee runs/mpsm_NT.log"
```

Implementation tests: `tests/unit/test_mpsm_core_wiring.py` (MPSM level
features, core detector single/doubled forward, replay equality and resized
pair alignment, real all-ones target, fake target, trainer view-major target
ordering) plus the existing dataset/transform/trainer/MPSM suites pass. A
two-batch GPU smoke run with the config produced focal, similarity_mse and
consistency terms with the expected shapes; no training result is implied.

## 3. Primary comparator and decision rule

Baseline: the existing Phase B raw arm at matched epoch 5,
`checkpoints/phaseb_NT/epoch_4_acc_0.979_auc_0.996.pth` (non-EMA weights),
scored in `outputs/lomo_nt_phaseB_raw_ep5.json`:

- NT hold-out frame AUC **0.6540**
- NT hold-out video AUC **0.6709**

On NT hold-out, 8,319 frames and 280 videos, using the paired video-clustered
bootstrap over identical frames/videos (`scripts/compare_holdout_runs.py`):

| id | decision | threshold |
|---|---|---|
| D5 | Does MPSM add transfer over the frequency fix? | At epoch 5 (`checkpoints/mpsm_NT/epoch_4_*.pth`), hold-out **frame** AUC delta vs `phaseb_NT` raw ep5 **>= +0.010** and its 95% paired video-clustered bootstrap CI excludes zero. Video AUC delta is reported as secondary and must be in the same direction, but does not rescue a failed frame test. |
| D6 | Mechanism signature (roadmap E10 mid-gate check) | At the epoch-5 MPSM checkpoint, mean mid-level attention gate (spatial and sample mean of `A1_mid` and `A2_mid`, reported separately and combined) **> 0.30**, compared with the same measurement on `phaseb_NT` ep5. This is a mechanism diagnostic; it does not override D5. |

The first decision point is epoch 5. If D5 fails, MPSM is recorded as a
documented negative and no Celeb-DF read is made; later epochs are not used to
rescue the primary decision. The run is stopped by the project owner, not
automatically.

## 4. Registered Celeb-DF read (only after a D5 pass)

If and only if D5 passes, score the epoch-5 checkpoint once on Celeb-DF v2 test
(report-only; per-frame predictions saved), simultaneously with the NT hold-out
report. This is the **tenth read on a frequency-fixed model** (the earlier nine
reads are disclosed in `docs/research/phase-c-plan.md` and the status report)
and no checkpoint, threshold, epoch budget, loss weight or recipe decision may
use it. Read command:

```bash
PYTHONPATH=src /home/mahdi/miniconda3/envs/rfam/bin/python src/evaluate.py \
  --checkpoint checkpoints/mpsm_NT/epoch_4_*.pth \
  --output outputs/lomo_mpsm_ep5.json \
  --ffpp-root /mnt/d/Dataset/FF_nys_prep_with_mask/ --holdout-manipulation NT \
  --n-bootstrap 2000 --save-predictions
```

## 5. Disclosures and limits

- `phaseb_NT` predates the C0.3 global seed and was run unseeded; the MPSM run
  uses `seed: 0`. The matched comparison therefore also differs by seed.
- `phaseb_NT` logged EMA as enabled, but the baseline uses its non-EMA epoch-5
  checkpoint (`use_ema: false`), so raw weights are unaffected by EMA updates;
  the MPSM run sets `ema_decay: 0`.
- The legacy similarity weight was 10.0; choosing 5.0 before any run is a
  declared starting point, not a tuned value, and no weight sweep will be
  selected on Celeb-DF.
- The existing `make_mask` threshold 0.15 and `make_similarity_map` k=5 are
  unchanged; the target is augmentation-aligned through replay so the mask is
  computed in the same spatial coordinates as each augmented RGB view.
- A positive D5 would earn only the claim that local patch-similarity
  supervision adds held-out manipulation transfer over the frequency fix at
  matched epoch 5; it is not evidence that MPSM generalises across datasets
  until the registered single Celeb-DF read and (if pursued) multi-fold runs
  support it.
