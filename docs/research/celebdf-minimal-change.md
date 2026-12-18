# Celeb-DF cross-dataset: the smallest change with the largest effect

**Scope:** research only, no code changes. All levers below are configuration keys that already
exist in `configs/rfam_core_focal_gpu.yaml`.

**Evaluated model:** `checkpoints/rfam_core_focal_all/last.pth` — Xception, RFAM attention gates,
concat fusion, dual RGB/DCT-high-pass streams, 7008-d head. Celeb-DF v2 frame-level AUC **0.7160**
(CORE protocol: 518 videos, 3 fps, MTCNN expand 0.15, 299 px, 20,116 frames).

---

## 1. Bottom line

Change one line:

```yaml
loss:
  - name: consistency_cos
    weight: 2.0
-   levels: high
+   levels: full
```

The consistency term is currently **numerically inert**: it contributes ~1e-5 to the total loss.
It is not a matter of the weight being too small — the feature slice it is computed on has collapsed
to view-invariance, so the loss it produces is ~3e-6 no matter what `weight` is set to (already
3.4e-6 by epoch 4). `levels: full` restores it to ≈0.02–0.05, i.e. **~10,000× larger**, which is
the magnitude regime where CORE's published cross-dataset gains actually come from.

Expected effect: **+1.5 to +4 AUC** on Celeb-DF v2 (CORE's own ablation moves 70.01 → 77.27 for the
same class of change; see §3). Cost: one full retrain — 1.63 h/epoch on the 3060. The baseline did
not run the configured 50 epochs: it died mid-epoch 32, so `last.pth` is the end of epoch 32 and the
matched budget is **32 epochs (~52 h)**. Zero architecture change, zero inference cost, zero change
to the evaluated checkpoint structure.

Step 1 (free) is already done: every saved checkpoint was scored on the full v2 test set, and
checkpoint selection yields no free win — the best one (`epoch_19`, +1.3) is within selection noise
and below the plain Xception baseline. See §4.

---

## 2. Evidence that the consistency term is dead

### 2.1 Training log

`logs/rfam_core_focal_all.log`, 538 logged steps:

| `consistency_cos` | count |
|---|---|
| 0.0000 | 368 |
| 0.0001 | 117 |
| 0.0002 | 27 |
| ≥0.0003 | 26 |
| 0.0044 (max, first step) | 1 |

With `weight: 2.0` the term peaks at `2 × 0.0044 = 0.009` against `focal = 0.171` (≈5 %) at step 1,
and by mid-training is `2 × 0.0000` against `focal = 0.0345` — i.e. **0.00 %**. The loss curve is
literally `loss = focal` for the entire run:

```
loss=0.1797  focal=0.1709  consistency_cos=0.0044   (first step)
loss=0.0420  focal=0.0420  consistency_cos=0.0000
loss=0.0345  focal=0.0345  consistency_cos=0.0000   (late)
```

### 2.2 Direct measurement on the trained checkpoint

Probe: 24 random FF++ training frames, two independent `DFDC_selim` draws (`two_transform: true`),
batch assembled exactly as the trainer does (`[view1 ; view2]`), cosine computed per level with the
same formula as `src/losses/consistency.py` (`((1-cos)²).mean()`).

Views genuinely differ — mean pixel L1 distance in normalized space **0.91**, max 4.46 — so this is
not a broken `TwoTransform` or a view-pairing bug. (`src/trainer/rfam_core_trainer.py`
concatenates both halves and `Detector.forward_rfam_core` splits at `n//2`; pairing is correct.)

| level | dims | mean cos(v1,v2) | consistency loss | × weight 2.0 | feature L2 norm |
|---|---|---|---|---|---|
| `full` | 7008 | 0.8363 | **4.87e-2** (0.017–0.049 across draws/checkpoints) | 9.73e-2 | 7.81 |
| `mid` | 1456 | 0.8402 | 6.52e-2 | 1.30e-1 | 3.26 |
| `high` (current) | 4096 | **0.99846** | **4.0e-6** (2.7–3.4e-6 everywhere) | 8.0e-6 | 0.78 |

The high-level slice is saturated: cos ≈ 0.9985 across two very different augmentations. The
attention-weighted, global-mean-pooled high-level features are almost blind to the augmentation,
so the penalty has nothing left to push against. With `weight: 2.0` the term is 0.008 % of focal.

**Consequence:** to reach the `full`-at-α=2 strength while keeping `levels: high`, you would need
`weight: ≈10,000–20,000`. Setting `weight: 100` — the value CORE found best cross-dataset — would
still leave the term at `4e-4`, i.e. ~1 % of focal. **Raising α alone cannot fix this.**

### 2.3 It collapsed immediately and never recovered

Same probe, three checkpoints from the run (different augmentation draws than §2.2, hence slightly
different `full` values):

| checkpoint | focal (γ=2) | `full` cos-loss | `mid` | `high` | α on `high` needed to match α=2 on `full` |
|---|---|---|---|---|---|
| epoch 4 | 0.0360 | 1.72e-2 | 4.23e-2 | **3.41e-6** | 10,094 |
| epoch 14 | 0.0866 | 3.16e-2 | 5.27e-2 | **2.98e-6** | 21,206 |
| last (epoch 32) | 0.0518 | 2.35e-2 | 3.17e-2 | **2.74e-6** | 17,120 |

The `high` slice is already dead at the first saved checkpoint, so the regulariser contributed
nothing for effectively the whole run — this is not a late-training collapse. Meanwhile `full` at
α=2 sits at **0.7–1.0 × focal**, exactly the band CORE operates in at α=1–2, which is why `full`
(not a larger α) is the right fix and why α=2 is a sane starting point afterwards.

### 2.4 It is not the loss formula

`src/losses/consistency.py` is algebraically identical to CORE's `ConsistencyCos`
(`MSE(cos, 1)` on `F.normalize(feat)`); `((1-cos)²).mean()` = `MSE(cos,1)`. The only differences are
the feature slice (`levels: high` here vs CORE's full penultimate feature) and α (2 vs 1–100).

---

## 3. Why this is the lever with the highest expected yield

CORE's cross-dataset ablation (Table 7, Celeb-DF column; Xception + DFDC_selim augmentation):

| α | Celeb-DF AUC |
|---|---|
| 0 | 70.010 |
| 1 | 75.718 |
| 2 | 77.267 |
| 5 | 77.091 |
| 10 | 75.737 |
| 100 | **79.448** |

and their augmentation ablation (Table 8, Table 5):

| setup | Celeb-DF AUC |
|---|---|
| Xception, no augmentation | 73.040 |
| Xception+ (DFDC_selim, α = 0) | 70.010 |
| CORE (DFDC_selim, α = 100) | 79.448 |
| CORE (RaAug, α = 100) | 66.983 |

Two things to read out of this:

1. **DFDC_selim augmentation is harmful without the consistency term** (73.04 → 70.01). The strong
   augmentation is only a *win* because the consistency loss forces the representation to be
   invariant to it. The consistency term is the enabling mechanism, not a side dish.
2. Our model sits at **71.60**, i.e. essentially on CORE's α ≈ 0 line (70.01). That is a
   quantitative confirmation, independent of the loss logs, that we are running "strong
   augmentation, no invariance regulariser" — the configuration CORE measured as *worse than doing
   nothing*.

So the current cross-dataset deficit is not an architecture problem. It is a fifteen-character
config value that silently disabled the single most important regulariser in the recipe we are
reproducing.

---

## 4. Step 1 result — measured: checkpoint selection is noise-limited

All eight saved checkpoints scored on the full 20,116-frame v2 test set
(`docs/research/probes/eval_checkpoints_celebdf.py`). The harness reproduces the stored summary
exactly — `last` → 0.7160 / video 0.7928, `best_acc_0.938` → 0.7088 / video 0.7790 — so the
deltas are real.

| epoch | FF++ val AUC | Celeb frame AUC | video AUC | Δ frame vs `last` |
|---|---|---|---|---|
| 4 | 0.970 | 0.6456 | 0.6864 | −7.0 |
| 9 | 0.970 | 0.7083 | 0.7709 | −0.8 |
| 14 | 0.973 | 0.7015 | 0.7589 | −1.5 |
| **19** | 0.978 | **0.7287** | **0.8055** | **+1.3** |
| 24 | 0.9805 | 0.6760 | 0.7424 | −4.0 |
| 25 | 0.9823 | 0.7088 | 0.7790 | −0.7 |
| 29 | 0.9812 | 0.7085 | 0.7856 | −0.8 |
| 31 (`last`) | 0.9819 | 0.7160 | 0.7928 | — |

Paired video-clustered bootstrap (`probes/paired_bootstrap.py`, 1000 reps, resampling the 518
videos):

| checkpoint | Δ frame AUC | 95% CI | P(Δ > 0) |
|---|---|---|---|
| epoch 19 | +0.0127 | [−0.0008, +0.0263] | 0.967 |
| epoch 24 | −0.0400 | [−0.0553, −0.0246] | 0.000 |

**Finding 1 — checkpoint variance dominates the effect we expect to measure.** Epoch-to-epoch
spread is σ ≈ 2.6 AUC points (range 8.3); adjacent epochs differ by up to 3.3 (epoch 24 → 0.676,
epoch 25 → 0.709). The single-comparison sampling CI is ±1.35. Against that, the fix's expected
+1.5…+4 is 1–3σ — *detectable, but only if the comparison is designed for it*.

**Finding 2 — `epoch_19` is not a free win.** +1.27 over `last`, but the 95% CI includes 0, it is
the maximum over 8 checkpoints drawn from a σ = 2.6 distribution (expected max-of-8 inflation ≈
+0.7), and it was selected on the test set. Reporting 0.7287 as the model's score would be
test-set selection.

**Finding 3 — in-domain val AUC is not a usable selector.** Spearman ρ = 0.56, p = 0.15 (n = 8).
The best FF++ checkpoint in the run (0.9823, epoch 25) scores 0.7088 while epoch 19 at 0.978
scores 0.7287.

**Finding 4 — the baseline did not finish.** `last.pth` is epoch 32/50 (it died at batch
8500/8526 of epoch 33), not the end of the configured schedule. The matched budget for the retrain
is therefore **32 epochs ≈ 52 h**, and since `StepLR(step_size=10)` is absolute-epoch based, a
32-epoch rerun reproduces the baseline's LR trajectory exactly.

### What this means for judging the retrain

A single-checkpoint comparison cannot resolve the change. Use:

- the **mean frame AUC over a matched epoch grid** (e.g. epochs 19, 24, 29, 32 in both runs),
  baseline = **0.7073** over those four — CI roughly ±0.7 rather than ±1.35;
- the **mechanism signatures**, which are not noise-limited: `consistency_cos` alive at 0.02–0.05
  during training, and the expected *trade* (FF++ val AUC falls while Celeb-DF rises). If
  `consistency_cos` is alive and FF++ val AUC drops but Celeb-DF is flat, the fix is working and
  α is too small — that is a tuning answer, not a null result.

## 5. Ranked levers (config-only)

| # | change | expected Δ AUC (Celeb-DF v2) | cost | risk / note |
|---|---|---|---|---|
| **1** | `consistency_cos.levels: high` → **`full`** | **+1.5 … +4** | 1 retrain | The term goes ≈3e-6 → 0.02–0.05. Highest confidence, smallest diff. |
| 2 | ~~re-evaluate the `epoch_*` / `best_*` checkpoints on v2~~ | **measured: +1.3 at best, CI includes 0** | done (§4) | Not a free win. Checkpoint variance σ ≈ 2.6 dominates; `last`/`epoch_29` are the defensible picks. |
| 3 | α sweep with `levels: full`: 2 → 10 → 100 | +0 … +2 on top of #1 | 3 retrains | CORE's curve is non-monotonic (75.74 at α=10 vs 79.45 at α=100), so seed noise ≈ ±1.5; needs ≥2 seeds to read. |
| 4 | Focal → `ce` (`real_weight` stays 1/1) | ±0.5 | 1 retrain | CORE uses CE. Focal γ=2 up-weights hard examples, which on a domain-shifted target are often the corrupted ones. Cheap to test, direction uncertain. |
| 5 | `rgb_only: true` (diagnostic) | −? / +? | 1 retrain | Quantifies the DCT stream's cross-dataset contribution. RFAM's own ablation gives the frequency stream only +0.10 in-dataset; if it is *negative* cross-dataset that is a finding, not a fix. |
| 6 | `training.freeze_early_bn_blocks: 0` → 1–2 | unknown | 1 retrain | The backbone BN running stats are shared between two very different input distributions (RGB and DCT high-pass). Plausible domain-shift fix, no supporting evidence yet. |
| 7 | `fusion.name: concat` → `mpsm` (k=5) | +1.18 in-dataset (RFAM Tab. 4) | 1 retrain from scratch | Config-only but *architectural*: head becomes 625-d, MPSM requires the similarity/segmentation losses to be used as intended. Not the "smallest change". |

### What about the weight (α)?

Leave it at `2.0` for the first retrain. With `levels: full` the term measures 0.017–0.049 while focal
measures 0.036–0.087, so α=2 puts consistency at **0.7–1.0 × focal** — the same band CORE operates in
at their α=1–2. The published weight therefore transfers as-is once the feature slice is fixed; it was
the slice that was off by ~10⁴, not the weight.

| α (with `levels: full`) | consistency term | ÷ focal | reading |
|---|---|---|---|
| 2 | 0.034–0.098 | 0.7–1.0 | CORE's α=1–2 regime — controlled first run |
| 10 | 0.17–0.49 | 3.6–4.8 | CORE's α=5–10 regime |
| 100 | 1.7–4.9 | 36–48 | CORE's best-cross-dataset regime (79.45); classifier receives the least signal |
| ~10⁴ | 170–490 | — | what it would take to make today's `high` slice bite. Not an option — it would swamp the classifier |

Two rules:

1. **One change per run.** If `levels` and `weight` move together, a null result is uninterpretable.
2. **α is training-only.** It is skipped at inference (`LossComposite` drops consistency when
   `training=False`), so raising it changes nothing about the exported model, the protocol, or the
   evaluated checkpoint — only the run.

Why a larger weight cannot substitute for the fix: the gradient of `((1−cos)²)` w.r.t. cos is
`2(1−cos)`. At the `high` slice's cos = 0.9985 that is **0.003**, ~300× weaker than at a healthy
cos ≈ 0.7, *before* the 4096-d mean dilutes it further. Matching the target gradient scale needs
α ≈ 10³–10⁴, not 10.

At α=100 the failure mode is not "over-regularised accuracy" in the abstract — it is that the
classifier's gradient becomes a rounding error. Watch FF++ val AUC: a drop to ~0.85 with Celeb-DF
improving is the regulariser working; a collapse with *both* falling means the run is starved, not
regularised. There is also a degenerate optimum to keep in mind: `((1−cos)²)` is minimised by
*collapsing the features to a constant* (all cos → 1), and the only thing opposing that is the
classification term. This is why the α exponent is a dial to be swept upward slowly, not a
throughput knob.

**What `levels: full` actually measures.** Pooled feature norms and their share of the full vector's
squared norm, measured on `last.pth` (`probes/probe_attention_gates.py`):

| level | pooled norm | share of ‖full‖² | gate means (RGB / freq) |
|---|---|---|---|
| low | 7.08 | **74.8 %** | 0.93 / 0.41 |
| mid | 3.92 | 24.1 % | **0.18 / 0.10** |
| high | 0.84 | 1.1 % | 0.64 / 0.19 |

The cosine on the 7008-d vector is therefore ~75 % low-level consistency — consistent with the
measured per-level values (cos 0.838 low / 0.840 mid / 0.836 full). That is *fine* for the intended
effect: the low-level slice is the most augmentation-sensitive block, and it is the one whose
shortcuts (compression, resampling, blur) the DFDC_selim augmentations corrupt. If a semantic-feature
target is wanted instead, `mid` (loss 0.032–0.065, ratio 1.2–2.4 at α=2) is the only level with both
a live gate and a live consistency signal — `high` is a dead end at any weight.

### Explicitly not recommended

- **`real_weight: 4.0`** (CORE's (4,1)). Our config already balances 1:1 by construction
  (`balance.real_duplicates: 2`, `fake_keep_ratio: 0.5`) and uses a stratified sampler; CORE needs
  (4,1) only because their FF++ split is not balanced. `src/config.py::_validate_single_balancing_rule`
  rejects the combination outright, and on already-balanced batches it makes real gradients dominate.
- **`augmentation.name: RaAug`.** CORE measures it far worse than `DFDC_selim` cross-dataset
  (66.98 vs 79.45). Keep `DFDC_selim` + `two_transform: true`.
- **Changing `dataset.quality`.** The `quality` field is vestigial (assigned in
  `datasets/{base,ff,celeb_df}.py`, never read). Switching FF++ quality requires re-running
  preprocessing over 21 GB of frames, and is not a config-only change.
- **Copying CORE's `α=100` without fixing `levels`.** As shown in §2.2 this leaves the term inert.

---

## 6. Recommended order of work

1. ~~Score the six saved intermediate checkpoints on `Celeb-DF-v2-test-frames-full`.~~ **Done —
   §4.** Verdict: no free win. `last` (epoch 32, 0.7160) and `epoch_29` (0.7085) sit on the top
   plateau; `epoch_19` (0.7287) is a max-of-8 selection whose CI includes 0.
2. **The one-line `levels: full` change**, 32 epochs (matching the baseline's actual length),
   everything else identical so the delta is attributable. `outputs/celebdf_v2_sweep.json` is the
   baseline table to diff against.
3. **Evaluate on the matched epoch grid**, not on the best checkpoint: score epochs 19, 24, 29, 32
   of both runs and compare means (baseline 0.7073). Report the per-epoch curve, not one number.
4. **Watch the mechanism during training**, not just val AUC:
   - `consistency_cos` ≈ **0.02–0.05** from epoch 1 — not 0.0000. If it drops toward 1e-4 the slice
     is collapsing again and α must go up.
   - `consistency×weight / focal` ≈ **0.3–1.2** (CORE operates at α=1–2; `full` at α=2 gives
     0.7–1.0).
5. Only then sweep α (2 → 10 → 100). Because the fixed term is now ~10,000× larger than before,
   α=2 is already a real constraint; α=100 is an aggressive experiment. Judge on Celeb-DF, and
   expect FF++ val AUC to *drop* if the regulariser is doing its job.

### Exact commands

```bash
# --- step 2: the retrain (32 epochs, ~52 h) ---------------------------------
PYTHONPATH=src python -u src/train.py --config configs/rfam_core_full.yaml \
    > logs/rfam_core_full.log 2>&1
# `-u` matters: the step logger uses plain print(), so a piped stdout is
# block-buffered and a killed run loses its tail.

# --- step 3: score the matched grid of both runs ----------------------------
PYTHONPATH=src python docs/research/probes/eval_checkpoints_celebdf.py \
    --checkpoints 'checkpoints/rfam_core_full/epoch_19_*.pth'  \
                  'checkpoints/rfam_core_full/epoch_24_*.pth'  \
                  'checkpoints/rfam_core_full/epoch_29_*.pth'  \
                  'checkpoints/rfam_core_full/last.pth'        \
    --config configs/rfam_core_full.yaml \
    --save-scores outputs/celebdf_v2_scores_full \
    --out outputs/celebdf_v2_sweep_full.json

# --- step 3b: the paired test that decides it -------------------------------
python docs/research/probes/grid_compare.py \
    --baseline-dir outputs/celebdf_v2_scores \
    --new-dir      outputs/celebdf_v2_scores_full \
    --epochs 19 24 29 32
```

`grid_compare.py` resamples the 518 videos, recomputes the grid mean inside every replicate, and
reports the CI on the *difference of grid means*. Baseline grid = 0.7073 (epochs 19/24/29/32 =
0.7287 / 0.6760 / 0.7085 / 0.7160). Decision rule: claim a win only if the CI excludes 0 **and** the
mechanism signatures are present; a grid delta inside ±0.7 with a live consistency term means "α too
small", not "idea wrong".

---

## 7. Confidence and caveats

- The measurement in §2.2 is deterministic per checkpoint (24 frames, fixed seed) but the exact
  augmentation draw shifts `full` between 0.017 and 0.049; the finding is not sensitive to that —
  `high` is 2.7–3.4e-6 in every draw and every checkpoint, four orders of magnitude below `full`.
  The training log independently shows the same collapse.
- The expected +1.5…+4 AUC in §1 is a **transfer** from CORE's ablation, not a measurement on our
  model. It assumes our effective α after the fix lands in the α=1–2 regime — supported by the
  measured 0.7–1.0 × focal ratio in §2.3. CORE's own α-grid is non-monotonic at the ±1.5 AUC level,
  so a single-seed result between 0 and +2 would not falsify the recommendation; a result ≤ 0 would.
- Our model differs from CORE's in four ways that could damp the effect: focal instead of weighted
  CE, RFAM attention on a dual-stream concat instead of a single 2048-d feature, a 7008-d full
  vector for the consistency pair (`full`) instead of 2048-d, and V1/V2-stream feature concatenation
  inside that pair. The direction of all four is unknown; none of them plausibly *reverses* the
  mechanism.
- **What this checkpoint actually is, topologically.** Our attention block is paper-faithful (Eq. 4–5:
  concat → 1×1+BN+ReLU → 3×3 → sigmoid → split into A1/A2, independent sigmoids), but the fusion
  downstream of it is not RFAM's. RFAM's Eq. 6 is *additive* — `Ū = A1⊙U1 + A2⊙U2`, one fused map
  per level, which is then multi-scale-concatenated and fed to the MPSM (patch-similarity) head. Ours
  keeps the two streams separate through the gate, pools each, concatenates into a 7008-d vector and
  puts a linear classifier on it — i.e. **CORE's topology with RFAM's attention inserted**. MPSM
  alone is worth **+1.18 in-dataset** in RFAM's Table 4 (93.78 → 94.96). So the correct comparison
  for this model is CORE's α=0 line (70.01), not RFAM's 78.26: the residual gap to RFAM is
  architecture, not training recipe, and closing it is not a config-only change. This is also why the
  recommendation is calibrated to CORE's α-grid and not to RFAM's absolute numbers.
- **Detection threshold (§4).** A single-checkpoint comparison resolves ~±1.35 AUC (video-clustered
  95% CI), and epoch-to-epoch checkpoint variance is σ ≈ 2.6. An honest result therefore needs the
  matched-grid mean plus the mechanism signatures; a bare "0.7160 → 0.729" would be indistinguishable
  from checkpoint luck. CORE's own ablation is +7.3 (70.01 → 77.27), i.e. 5σ — ours will not be that
  clean, precisely because the baseline here is already an attention model at 0.716.
- Reference points on the same protocol: Xception 0.7304, CORE 0.7572, RFAM 0.7826, ours 0.7160
  (`last`, epoch 32). Mixed with the strongest checkpoint in the sweep we are at 0.7287, still below
  the plain Xception baseline — the gap is not a checkpoint-selection artefact.

## 8. Run record — `rfam_core_full`

| field | value |
|---|---|
| config | `configs/rfam_core_full.yaml` (single modelling diff: `levels: full`) |
| command | `PYTHONPATH=src python -u src/train.py --config configs/rfam_core_full.yaml` |
| started | 2026-11-30 14:56 (detached with `setsid nohup`, survives session end) |
| stopped | 2026-11-30 16:53, at the `Epoch 2/32` banner after epoch 1 — deliberate, to gate the 52 h decision |
| log | `logs/rfam_core_full.log` |
| checkpoints | `checkpoints/rfam_core_full/` (`last.pth` every epoch, `epoch_*` every 5) |
| budget | 32 epochs; measured 1.60–1.72 h/epoch at steps 100–300 → **~52 h, ETA 2026-12-02 evening** |

First logged steps — the term is alive, and `focal + 2·consistency_cos = loss` holds exactly:

```
[1/50/8526]   loss=0.1682  focal=0.1632  consistency_cos=0.0025  acc=0.6340  39s/6618s
[1/100/8526]  loss=0.1501  focal=0.1465  consistency_cos=0.0018  acc=0.6835  74s/6208s
```

Note the expected *direction*: 0.0018 at init (cos ≈ 0.96) is **not** the target — the trained baseline
measures 0.017–0.049. The signature of success is `consistency_cos` **rising** into that band as the
features become view-sensitive; the baseline's failure was the opposite (0.0044 at step 1 → 0.0000).

### Epoch-1 gate (run stopped deliberately after one epoch)

The run was stopped at the `Epoch 2/32` banner, i.e. after `last.pth` was written — never mid-epoch.
Both checkpoints are intact (`last.pth`, `best_acc_0.836_auc_0.948.pth`, 16:53).

| epoch 1 | val loss | acc | AUC | feat_norm | gap |
|---|---|---|---|---|---|
| baseline (`levels: high`) | 0.1449 | 0.8765 | 0.9340 | 23.48 | 0.3698 |
| new run (`levels: full`) | 0.2364 | 0.8356 | **0.9482** | **34.87** | 0.2494 |

`consistency_cos` decayed monotonically across the epoch: 0.0025 → 0.0018 → 0.0014 → 0.0013 →
**0.0007**, i.e. 0.06 % of focal by the last 50 steps. AUC is *higher* than the control while accuracy
is lower (better ranking, worse calibration).

#### Eval-mode features (24 frames, seed 0, same epoch both sides)

| level | new (`full`) cos | its loss | norm | baseline (`high`) cos | its loss | norm |
|---|---|---|---|---|---|---|
| **full** | **0.9851** | 0.00040 | 30.9 | **0.8815** | 0.0500 | 18.9 |
| low | 0.9390 | 0.00674 | 11.1 | 0.8552 | 0.0665 | 15.1 |
| mid | **0.9933** | 0.00015 | **28.8** | 0.9388 | 0.0151 | 10.5 |
| high | 0.8783 | 0.03047 | **0.01** | 0.9929 | 0.00020 | 0.23 |

This refutes the "BatchNorm artefact" hypothesis: eval mode agrees with the training log (0.0004 vs
0.0007), so the collapse is real. Three consequences:

1. **The term is not inert — it is over-effective.** `full` cos moved 0.881 → 0.985 in one epoch. The
   loss is small *because it succeeded*. The earlier "0.02–0.05 at α=2" estimate was measured on a
   `full` slice that had **never been trained**; the moment the term is actually minimised it goes to
   4e-4. That counterfactual was wrong.
2. **It saturates rather than constrains.** `((1−cos)²)` is trivially satisfiable, so it acts as a
   one-shot reshape of the feature space, not a persistent regulariser. **Sweeping α cannot fix this** —
   a larger α reaches the same saturation faster and pushes harder toward the trivial solution.
3. **The pressure is not distributed.** It landed on `mid` (cos 0.993, norm 10.5 → 28.8), while the
   `high` stream was switched off (norm 0.23 → 0.01) and `low` shrank (15.1 → 11.1). Norm inflation is
   the escape hatch: `((1−cos)²)` is scale-invariant but its gradient goes as 1/‖x‖, so inflating norms
   buys back effective signal without lowering the loss. `mid` is the semantic level, so homogenising
   it is exactly where the risk lies.

#### Cross-dataset (Celeb-DF v2, full 20,116-frame protocol)

| epoch 1 | frame AUC | EER | video AUC | Δ frame | 95% CI (518-video paired bootstrap) | P(Δ>0) |
|---|---|---|---|---|---|---|
| baseline (`high`) | 0.6603 | 38.48 % | 0.6934 | — | — | — |
| new (`full`) | 0.6446 | 39.87 % | 0.6658 | **−0.0157** | [−0.0486, +0.0159] | 0.18 |

**Verdict on the epoch-1 gate: no evidence of benefit, and the sign is against.** In-domain AUC rose
(+1.4) while Celeb-DF fell (−1.6 frame, −2.8 video) — the in-domain-up / cross-domain-down trade, and
the very pattern that makes the FF++ val curve a bad selector (§4). The difference is inside the
epoch-1 noise band (CI ±3.2, wider than the ±1.35 at convergence because a weakly-separated model
resamples worse), so this does not *refute* the lever either. What it establishes is that the mechanism
does not deliver its benefit early, and the mechanism analysis says it will not act as a sustained
pressure later either.

**Cheapest well-controlled continuation.** The baseline already has scored checkpoints at epoch 4
(0.6456) and epoch 9 (0.7083), so a run to epoch 9 (~15 h) yields two matched cross-dataset controls
instead of one. That is the smallest spend that can distinguish "the fix helps later" (needs ≥ +0.7 at
epoch 9) from "it does not" — and if epoch 9 is ≤ 0.7083, the 52 h run should not happen.

If the run dies, resume with the same config:

```bash
PYTHONPATH=src python -u src/train.py --config configs/rfam_core_full.yaml \
    --resume checkpoints/rfam_core_full/last.pth
```

**Resolved:** the baseline score dir now has `epoch_29` (0.7085 / video 0.7856, reproducing the sweep),
so the baseline grid evaluates to the true **0.7073**, not the 0.7092 stand-in. The new run's epoch-1
scores are in `outputs/celebdf_v2_scores_full/`, the matched baseline-epoch-1 control in
`outputs/celebdf_v2_scores_ep1_control/`.

---

*Numbers reproducible from the repo root with `PYTHONPATH=src` and the probes in
`docs/research/probes/`:

- `probe_level_cosine.py`, `probe_level_cosine_trajectory.py` — consistency magnitude per feature
  level (§2);
- `eval_checkpoints_celebdf.py` — the checkpoint sweep (§4), `--save-scores` for the paired test;
- `paired_bootstrap.py` — video-clustered paired bootstrap (§4);
- `grid_compare.py` — paired comparison of two runs on the matched epoch grid (§6);
- `probe_attention_gates.py` — attention gate means and per-level norm share (§5).

They load the config and checkpoints and compute numbers; they change nothing in the model, the
configs or the training path.*
