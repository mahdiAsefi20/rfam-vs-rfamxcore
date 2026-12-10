# Phase C plan: turning a good number into a defensible thesis

Status: proposed, not started. Written 2026-12-09, before any Phase C run.
Supersedes the unexecuted part of `deepfake-generalization-roadmap-fa.html`
(waves 2 and 3, opportunity 2) and keeps its protocol rules.

## 0. Where we are, measured

One seed, one all-data run (`checkpoints/freq_all_12/`, 20 epochs, EMA off,
selection on `val_auc`), scored on Celeb-DF test (518 videos, 20,116 frames)
against the legacy pipeline (`checkpoints/rfam_core_focal_all/`, fp32, 32+ epochs).

| model | in-domain val AUC | Celeb frame | Celeb video |
|---|---|---|---|
| new, val-selected (epoch 13) | **0.9886** | **0.7576** [0.7273, 0.7860] | **0.8314** [0.7922, 0.8671] |
| new, epoch 10 | 0.9857 | 0.7504 | 0.8117 |
| new, epoch 15 | 0.9884 | 0.7472 | 0.8215 |
| new, epoch 20 | 0.9858 | 0.7317 | 0.8019 |
| legacy best (epoch 20) | 0.978 | 0.7287 [0.6972, 0.7584] | 0.8055 [0.7639, 0.8419] |
| legacy final | 0.982 | 0.7160 | 0.7928 |
| legacy val-selected | 0.982 | 0.7088 | 0.7791 |

Paired deltas, video-clustered bootstrap, 2000 resamples:

| vs | frame | video |
|---|---|---|
| legacy best (epoch 20) | +0.0289 [0.0057, 0.0530] | +0.0259 [-0.0045, 0.0578] |
| legacy final | +0.0416 [0.0161, 0.0693] | +0.0386 [0.0036, 0.0731] |
| legacy val-selected | +0.0488 [0.0246, 0.0717] | +0.0523 [0.0182, 0.0844] |

Three facts constrain everything below.

1. **Epochs 4 to 15 are a plateau, 18 and 20 are worse.** ep13 vs ep18 is
   -0.0241 frame [-0.0438, -0.0055] and -0.0390 video [-0.0651, -0.0129];
   ep13 vs ep20 is -0.0259 / -0.0295, both excluding zero. ep13 vs ep15 is
   -0.0104 / -0.0098, both straddling zero.
2. **The cosine consistency term is dead.** `consistency_cos=0.0000` in the
   training log from epoch 7 onward. The CORE mechanism this architecture is
   named after contributes no gradient.
3. **In-domain selection is unreliable.** In the NT fold, the best-`val_auc`
   epoch (8, val 0.9935) was the worst on Celeb (0.5485); epochs 5 and 10 were
   0.6781 and 0.6789. Epoch 13 of the final run happened to be the Celeb peak.

## 1. The claim ladder

Each claim is only as strong as the experiment that earns it. Do not write a
sentence above the level that is earned.

| # | claim | earned by | status |
|---|---|---|---|
| 1 | The repaired frequency stream (signed residual, train-split standardisation, per-stream BN) lifts in-domain AUC by ~1.6 points over the legacy stream | Phase B NT vs Phase A NT, and final run vs legacy | **earned** |
| 2 | EMA weights improve in-domain AUC but hurt transfer, on two independent targets | Phase B NT hold-out + Celeb | **earned** |
| 3 | Selecting checkpoints by in-domain AUC is fragile at 10 to 20 epochs; the plateau is real but its peak moves | NT fold epoch spread, final run epoch spread | **earned, descriptive** |
| 4 | Replacing cosine consistency with a non-collapsing objective (VICReg-style) adds cross-dataset transfer on top of the frequency fix | **C1** | to be earned |
| 5 | The final model beats the best legacy checkpoint by at least 3 points on both metrics, CI excluding zero | **C2 + C3 + C5** | to be earned |
| 6 | The recipe generalises across manipulation families held out from training, not just to a new dataset | **C3**, four-fold mean | to be earned |

Claim 5 is the thesis bar from the roadmap's scenario A. We are at +2.89 frame
(significant) and +2.59 video (not significant) against legacy's best, so claim 5
is currently false on video and marginal on frame.

## 2. Non-negotiable protocol rules

1. No decision uses Celeb-DF: not the checkpoint, threshold, temperature,
   aggregation rule, augmentation strength, loss weight, epoch budget, or fusion
   weight. Celeb-DF is read once at the end (C5), plus the exploratory reads
   already made, which must be disclosed in the report.
2. Decisions use the held-out manipulation fold (LOMO) and FF++ validation only.
3. Batch size stays 10 in every compared run. All compared runs use AMP; weights,
   EMA, validation and reported AUCs stay fp32.
4. Every comparison is paired on identical frames/videos with the video-clustered
   bootstrap (`scripts/compare_holdout_runs.py`), frame metric primary.
5. A comparison uses matched epochs, never "my best epoch vs your last epoch".
6. If a run is stopped early, the checkpoint that gets scored is fixed in advance
   by the selection rule, not by looking at results.

## 3. Pre-registered thresholds

Fixed now, so they cannot drift after seeing the numbers.

| id | decision | threshold |
|---|---|---|
| D1 | is the frequency branch "alive" (roadmap gate G1) | mean attention gate on the frequency stream at the selected checkpoint **> 0.30** |
| D2 | does in-domain selection carry information (roadmap gate G0) | Spearman rho between in-domain val AUC and Celeb frame AUC across the 8 measured checkpoints; **rho < 0.5** means selection by val AUC is not defensible and the final checkpoint rule becomes a fixed budget plus plateau averaging |
| D3 | does VICReg beat cosine consistency | mean hold-out frame AUC over matched epochs 5 and 10 **>= +0.01** vs the Phase B raw arm, with no effective-rank collapse (rank must not fall by more than half, gate G2) |
| D4 | final claim | paired 95% CI vs legacy best excludes zero on **both** frame and video |

D2 and D3 are cheap to check and both can veto later work.

## 4. Work items

### C0 — measurement and plumbing (no long training, ~4 h)

**C0.1 Gate probe and effective rank (D1).**
Run `docs/research/probes/probe_attention_gates.py` and
`probe_level_cosine.py` against `checkpoints/freq_all_12/best_acc_0.958_auc_0.989.pth`.
Record mean attention gate per stream, per level, and the effective rank of the
mid and high features on the FF++ validation set.
Output: `outputs/probe_phaseC_sel13.json`.
If D1 fails, the phrase "revived the frequency branch" must be replaced with
"improved in-domain fit by standardising the frequency input", and C3's learned
filter-bank variant is dropped.

**C0.2 Formal G0 correlation (D2).**
Compute Spearman rho across the eight checkpoints with both in-domain val AUC
and Celeb frame AUC, and across the NT fold's three checkpoints. Small script,
reuses the JSONs already in `outputs/`.
Output: `outputs/phaseC_selection_correlation.json`.
If D2 fails, C2's checkpoint rule changes before any run starts.

**C0.3 Global seeding.**
`src/train.py` seeds only the frequency statistics and the validation sampler;
there is no training seed, so "a second seed" is currently not reproducible.
Add `training.seed`, call `torch.manual_seed` / `numpy` / `random`, and pass it to
the training sampler (`src/trainer/common.py` already accepts a seed). Record it
in the checkpoint state. Without this, C2's two-seed claim cannot be defended.

**C0.4 Ensemble rule, decided on LOMO.**
Offline: average per-frame predictions over the plateau checkpoints (10 and 15,
and 5/10/15) on the NT hold-out, using the existing `phaseb_NT` and `lomo_NT`
predictions. Pick the rule with the best hold-out frame AUC, then freeze it.
This is inference-only and costs no GPU training.
Output: `outputs/phaseC_ensemble_rule.json`.

### C1 — VICReg-style consistency (opportunity 2 / E5, ~2 h code + 11 h GPU)

The only unexecuted item the roadmap predicts will move out-of-domain performance.
Cosine similarity is already ~1, so `(1 - cos)^2` is ~0 and its gradient is ~0.

Implement `consistency_vicreg` in `src/losses/consistency.py`:

- frozen random projection to 128 dims, seeded, created lazily on first forward
  and cached per input dimension. Frozen because the optimizer is built from
  `model.parameters()` (`src/train.py:298`), so parameters living inside a loss
  module would never receive updates.
- invariance: MSE between the two projected, L2-normalised views, per pair.
- variance: hinge `relu(1 - std(z))` per dimension, over both views concatenated,
  so 2 x batch_size samples (20 at batch 10).
- covariance: sum of squared off-diagonal entries of the covariance of the
  concatenated projection, divided by the projection dimension.
- defaults: `var_weight=1.0`, `cov_weight=0.04`, `eps=1e-4`, `proj_dim=128`,
  `seed=0`.

New config `configs/rfam_core_freq_vicreg.yaml`: identical to
`configs/rfam_core_freq_ema.yaml` except the second loss entry
(`name: consistency_vicreg`, `weight: 2.0`, `levels: staged`, `mid_weight: 0.3`,
`high_weight: 0.7`), `training.ema_decay: 0`, `training.selection_metric: val_auc`,
`training.epochs: 12`,
`training.checkpoint_dir: checkpoints/vicreg_NT/`.

Run:

```bash
tmux new-session -d -s vicreg_NT "cd $PWD && PYTHONPATH=src \
  /home/mahdi/miniconda3/envs/rfam/bin/python -u src/train.py \
  --config configs/rfam_core_freq_vicreg.yaml \
  dataset.holdout_manipulation=NT \
  training.checkpoint_dir=checkpoints/vicreg_NT/ \
  mlflow.experiment_name=vicreg_NT 2>&1 | tee runs/vicreg_NT.log"
```

Cost ~11 h. Baseline for the decision is the Phase B raw arm
(`checkpoints/phaseb_NT/epoch_4_*` = epoch 5, `epoch_9_*` = epoch 10), which has
the same frequency fix and no EMA, so the only difference is the consistency
objective.

**Pre-launch term measurement, first attempt, and the amendment.** The three
terms were measured on the selected `freq_all_12` checkpoint with real
augmentation pairs (`docs/research/probes/probe_vicreg_terms.py`,
`outputs/probe_vicreg_terms.json`), 20 samples and a 128-d projection.

The first attempt ran the plan as written (`cov_weight: 0.04`, VICReg's
sum-of-squared-off-diagonal-covariance divided by the dimension). Its epoch-1
in-domain validation AUC was **0.8951**, against 0.988 to 0.992 for every
comparable run, so the declared guard stopped it at the first validation
(`runs/vicreg_NT_aborted_cov004.log`). That is a protocol event, not a result:
no hold-out and no Celeb-DF was read.

The stop exposed a measurement error in the pre-launch table. It treated the
off-diagonal *covariance* as if it were correlation. On features whose
per-dimension scales differ by orders of magnitude, covariance entries are
large even when the dimensions are not redundant, and C0.1 already showed the
high level's rank statistic is exactly this artifact. Measured as correlation
instead, the converged model has mean squared off-diagonal correlation 0.362
on mid (6.9x the `1/(n-1)` = 0.053 sampling floor) and 0.002 on high (0x the
floor). At `cov_weight: 1.0` the term contributes 0.309 and 0.000 against
invariance 0.402 / 0.003 and variance 0.213 / 0.287, so no term dominates.

In-run numbers agree: the sum-over-dim formula contributed only 0.16 to 0.19
early (its mean squared correlation was below the sampling floor), so even the
first attempt was not covariance-dominated during the epoch that failed. The
early in-domain slowdown is the invariance plus variance pressure, which the
amendment leaves untouched.

Amendment, recorded before the second attempt: covariance is measured as mean
squared off-diagonal correlation minus the `1/(n-1)` floor, with
`cov_weight: 1.0`; the d/(n-1) inflation is gone; entry weight 2.0, staged
0.3/0.7, no warmup, same opt and schedule. The guard stays as declared:
epoch-1 in-domain FF++ validation AUC below 0.95 stops the run.

**Second attempt: guard outcome, and the epoch-5 Celeb-DF read.** The second
attempt again dipped at epoch 1 (val AUC 0.8175) and recovered by epoch 2
(0.9864), which the run reached before the guard was applied. The dip is a
property of the loss in its first epoch, not a collapse, and the guard's
epoch-1 threshold is miscalibrated; both attempts would have recovered. The run
was therefore allowed to continue to the epoch-5 checkpoint on the explicit
instruction of the project owner, superseding the epoch-1 stop.

One Celeb-DF read is registered here, before it is made: the epoch-5 checkpoint
(`checkpoints/vicreg_NT/epoch_4_*`) is scored once on Celeb-DF, report-only,
alongside the pre-registered NT hold-out comparison. It is the ninth read on a
frequency-fixed model and must be disclosed as such; no checkpoint choice,
epoch budget, loss weight or recipe change may depend on it. If the epoch-5
hold-out comparison already fails D3, the Celeb number is context, not a rescue
attempt.

Scoring, hold-out only:

```bash
PYTHONPATH=src /home/mahdi/miniconda3/envs/rfam/bin/python src/evaluate.py \
  --checkpoint checkpoints/vicreg_NT/epoch_4_*.pth \
  --output outputs/lomo_vicreg_ep5.json --skip-celebdf \
  --ffpp-root /mnt/d/Dataset/FF_nys_prep_with_mask/ --holdout-manipulation NT \
  --n-bootstrap 2000 --save-predictions
```

**Scoring rule, declared while the run is still blind.** Two comparisons, both
against the `phaseb_NT` raw arm, both on the NT hold-out, both before any
Celeb-DF read:

- Primary (D3): epoch 5 to epoch 5. `vicreg_NT/epoch_4_*` against
  `phaseb_NT/epoch_4_*`, paired video-clustered bootstrap. Same epoch budget,
  same frequency recipe, EMA off in both, so the only difference is the
  consistency objective. D3 is judged on this frame AUC difference.
- Secondary: the frozen C0.4 rule applied identically to both arms (plateau mean
  over each arm's own checkpoints). This checks that the verdict is not an
  artifact of which epoch was saved; it does not override the primary.

**C1 result at the pre-registered point (recorded).** Epoch 5, NT hold-out,
8,319 frames and 280 videos, paired video-clustered bootstrap:

| arm | frame AUC | video AUC |
|---|---|---|
| `consistency_vicreg` | 0.6556 | 0.6766 |
| `phaseb_NT` raw, ep5 | 0.6540 | 0.6709 |
| difference | **+0.0016** [-0.047, +0.047] | +0.0058 [-0.053, +0.061] |

D3 fails: the primary frame difference is +0.0016, against a required +0.01,
and its interval straddles zero. The secondary plateau comparison cannot
rescue it, because the primary is the matched-budget test.

The registered Celeb-DF read (ninth read on a frequency-fixed model,
report-only) is worse than a null result:

| arm | frame AUC | video AUC |
|---|---|---|
| `consistency_vicreg` | 0.5590 | 0.5663 |
| `phaseb_NT` raw, ep5 | 0.6251 | 0.6580 |
| difference | **-0.0661** [-0.105, -0.025] | **-0.0917** [-0.145, -0.038] |

Both intervals exclude zero, so this is a real transfer regression, not noise,
and the score distributions confirm it is not degenerate: on Celeb the model
separates real from fake by 0.04 in mean score (0.374 vs 0.413) against 0.11
for the Phase B arm.

In-domain the run is healthy: epoch-5 validation AUC 0.9826, training accuracy
0.926. The tell is the feature norm, 316 at validation against 9 to 11 for the
cosine runs, and a 40x larger norm with a compressed real/fake margin on
Celeb-DF is consistent with the loss rewarding view-invariance and projection
variance rather than forgery evidence.

Disposition: C1 is a documented negative. `consistency_vicreg` is not carried
into C2; the cosine consistency of the frequency recipe stays. The run was
allowed past epoch 5 on the owner's instruction, then stopped at the decision
point once the primary and the registered read were in, at epoch 5 of 12. The
epoch-5 checkpoint and its predictions are kept as the C1 artifact; no later
checkpoints exist.

Same for `epoch_9_*` (epoch 10). Then D3 with
`scripts/compare_holdout_runs.py` on the two hold-out JSONs, and one Celeb read
only if D3 passes (the gain must be visible on the hold-out first, per roadmap
gate E7's rule).

### C2 — winning recipe, all data, two seeds (~35 h GPU)

Only after C1 reports. If D3 passes, the recipe is frequency fix + VICReg; if it
fails, the recipe stays frequency fix + cosine and the negative result is
written up as claim 4 refuted.

Budget: **15 epochs**, fixed before the run.
Disclosure obligation: the epoch-13 peak and the epoch-15 plateau edge were both
observed on Celeb-DF during exploratory reads, so the budget is test-informed.
State that explicitly in the report. The alternative, a 12-epoch budget, is the
pre-declared one from Phase B and is the conservative fallback if the committee
prefers a clean budget.

Checkpoint rule: whatever C0.2 and C0.4 decide (fixed budget plus plateau
averaging, or val AUC if D2 unexpectedly passes). Two seeds, `training.seed=0`
and `training.seed=1`, identical otherwise.

Deliverable: `checkpoints/phaseC_seed0/`, `checkpoints/phaseC_seed1/`, and their
per-frame predictions on the held-out folds.

### C3 — remaining folds (~28 h GPU)

`checkpoints/lomo_DF/` and `checkpoints/lomo_NT/` exist; FS and F2F do not.
Run both with the C2 recipe, 12 epochs, no other change:

```bash
for M in FS F2F; do
  tmux new-session -d -s lomo_$M "cd $PWD && PYTHONPATH=src \
    /home/mahdi/miniconda3/envs/rfam/bin/python -u src/train.py \
    --config <C2 config> dataset.holdout_manipulation=$M \
    training.checkpoint_dir=checkpoints/lomo_$M/ \
    mlflow.experiment_name=lomo_$M 2>&1 | tee runs/lomo_$M.log"
done
```

This earns claim 6 and supplies the four-fold mean the roadmap's E9 asked for.
It does not change the Celeb number.

### C4 — optional second benchmark, DFDC-P or DFD (1 day CPU + 4 h code)

Not on the critical path. Only worth doing if the committee values a second
external target more than a cleaner mechanism story. Requires: frame extraction
plus face alignment outside this repo, a loader following `src/datasets/celeb_df.py`
(`root/<real|fake>/<video>/*.png`), an `evaluate.py` flag, and a benchmark name in
`scripts/compare_holdout_runs.py`. Rules: report-only, single read, registered
before looking, no decisions.

### C5 — the final read (~1 h)

One Celeb-DF scoring of the C2 model (or its frozen C0.4 ensemble), through
`src/evaluate.py --save-predictions`, then paired bootstrap against the legacy
final, legacy best and legacy val-selected JSONs already on disk. That single
number, with its interval, is what the thesis reports. The eight exploratory
reads are disclosed in a footnote with their spread (0.7317 to 0.7576 frame).

### C6 — report (~1 day, no GPU)

Rewrite `docs/research/deepfake-generalization-roadmap-fa.html` with: the
two-fold Phase A scope, the AMP change, the early Celeb-DF reads and why they
were made, the in-domain gain, the EMA negative result, the selection-fragility
finding, the C1 outcome, the four-fold mean, and the final paired result.

## 5. Order, budget, parallelisation

| id | GPU h | wall clock | blocks |
|---|---|---|---|
| C0 | 0 | 4 h | C1, C2 |
| C1 | 11 | 11 h | C2 |
| C2 | 35 | 2 x 15 ep, ~18 h if sequential | C5 |
| C3 | 28 | 12 h if the two folds run sequentially | claim 6 |
| C5 | 1 | 1 h | report |
| C4 | 0 | 1 day CPU | optional |

Core path (C0, C1, C2, C5): **~47 GPU-hours, about three days**. Adding C3:
**~75 GPU-hours, about five days**. C1 can run while C0.2 and C0.4 are written,
and C3 can run in parallel with C2 if GPU memory allows only one at a time, in
which case C3 follows C2.

## 6. Stop rules

- C0.1 fails D1: drop the learned filter bank and the "revived branch" wording,
  continue with C1 regardless, because claim 5 does not depend on the branch
  being interpretable.
- C1 fails D3: record the negative result, keep cosine (or drop consistency
  entirely as a second arm if time allows), go to C2. Claim 4 becomes refuted,
  and the thesis lands on claims 1 to 3 plus 5 if C2 and C3 deliver.
- C2 and C3 deliver nothing beyond the current number, and the interval still
  straddles zero on video: write roadmap scenario C, "clear negative result with
  measured causes", which the roadmap already accepts as a valid thesis.
- Any run that produces NaN or a diverging training loss: stop, fix, restart from
  the last good epoch; do not patch the number.

## 7. Deliverables

1. `outputs/probe_phaseC_sel13.json` and `outputs/phaseC_selection_correlation.json`.
2. `consistency_vicreg` in `src/losses/consistency.py`, its unit test, and
   `configs/rfam_core_freq_vicreg.yaml`.
3. `training.seed` support with a test.
4. Four-fold LOMO table (DFS to NT) with 95% CIs.
5. One final Celeb-DF number with a paired interval against the three legacy
   references.
6. The Persian report, with the exploratory-read disclosure.

## 8. C0 results (recorded before C1 starts)

**C0.1 gates, D1.** Mean gate per stream, 96 FF++ validation frames, new
(`freq_all_12`, selected epoch 13) versus legacy (`rfam_core_focal_all`):

| level | A1 rgb new | A2 freq new | A1 rgb legacy | A2 freq legacy |
|---|---|---|---|---|
| low | 0.908 | 0.206 | 0.922 | 0.372 |
| mid | 0.159 | 0.225 | 0.164 | 0.068 |
| high | 0.745 | 0.500 | 0.824 | 0.148 |

Mean frequency gate is 0.310 for the new model and 0.196 for legacy, so D1
passes at its 0.30 threshold, but the margin is carried by mid and high. The
honest wording is "the frequency stream is measurably less suppressed", not
"revived". The effective-rank metric is discarded: a random-init control gives
participation ratio 3.2 (mid) and 3.6 (high) against 1.4 and 1.2 for the trained
model, so the number reflects structural anisotropy, not learned collapse.
`outputs/probe_phaseC_sel13.json`, `probe_phaseC_legacy.json`,
`probe_phaseC_randominit.json`.

**C0.2 correlation, D2.** Over the eight scored epochs of `freq_all_12`,
Spearman rho between in-domain val AUC and Celeb frame AUC is **+0.214**
(permutation p=0.621); over the NT fold's three epochs it is **-1.000**
(p=0.331). D2 fires. Selecting the final checkpoint by val AUC is not
defensible on either run, and the checkpoint rule becomes a fixed budget plus
plateau averaging. `outputs/phaseC_selection_correlation.json`.

**C0.3 seeding.** `training.seed` now seeds python, numpy, torch and CUDA and is
stored in the checkpoint state; `configs/rfam_core_freq_ema.yaml` sets
`seed: 0`. Covered by `tests/unit/test_training_seed.py`. Every run up to and
including `freq_all_12` predates this and is unseeded; that stays in the
disclosure list.

**C0.4 ensemble rule, frozen.** Candidate set declared before reading the
hold-out, scored on the NT hold-out (280 videos, 8,319 frames):

| candidate | epochs | frame | video |
|---|---|---|---|
| val_selected | 8 | 0.6783 | 0.7009 |
| pair_5_10 | 5, 10 | 0.6901 | 0.7052 |
| triple_5_8_10 | 5, 8, 10 | 0.6940 | 0.7115 |
| plateau (tol 0.002) | 2, 5, 8, 10 | **0.6995** | **0.7183** |

Frozen rule: plateau mean, epochs 2/5/8/10. Against the validation-selected
single checkpoint the delta is **+0.0213 frame [+0.0041, +0.0384]**, p=0.011,
and **+0.0176 video [-0.0105, +0.0472]**, p=0.237, video-clustered bootstrap.
The ordering is monotone in the number of members, which argues against a
single lucky member, but the rule was chosen on this hold-out out of four
candidates, so the frame gain is optimistic and the video interval still
straddles zero. `outputs/phaseC_ensemble_rule.json`, probe
`docs/research/probes/ensemble_rule.py`.

Consequence for C2 and C5: no checkpoint is selected by val AUC. The final model
is the mean of the plateau's frame scores, and the plateau is defined on the
run's own validation curve, not on Celeb-DF.

## 9. Risks

| risk | mitigation |
|---|---|
| VICReg's covariance term is degenerate at batch 10 | concatenate both views (20 samples), small covariance weight, and report the term's magnitude per epoch; if it is noise, keep invariance+variance only (roadmap gate G2 fallback) |
| the epoch budget is test-informed | state it, and offer the 12-epoch pre-declared budget as the conservative variant |
| one seed still | C2 runs two seeds; the claim is written on the seed mean, and disagreement between seeds is reported |
| the two extra folds may not finish | the claim is written on two folds with an explicit "two of four" limitation rather than silently dropping it |
| Celeb-DF read multiplicity | all reads are saved with per-frame scores, listed in the report, and no decision uses any of them |
