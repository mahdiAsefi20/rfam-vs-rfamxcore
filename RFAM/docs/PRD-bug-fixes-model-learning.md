# PRD: Fix Critical Bugs Preventing/Degrading Model Training in RFAM

## Problem Statement

The RFAM (Local Relation Learning for Face Forgery Detection) project has multiple critical and high-severity bugs that prevent the model from training entirely or significantly degrade learning quality. The training shell script contains a typo that routes execution to inference mode instead of training. Debug `input()` calls in the dataset `__getitem__` method freeze the DataLoader. The optimizer is recreated every 10 epochs (losing Adam momentum state) instead of having its learning rate adjusted. Data augmentation is silently ignored. Three of four dataset classes (CelebDF, DFFD, DFDC) are broken due to incorrect parent constructor calls. The attention module uses Sigmoid instead of Softmax, producing unnormalized attention weights that destabilize gradient flow. These issues together mean the model cannot learn effectively in its current state.

## Solution

Fix all identified bugs in order of severity — blockers first, then learning-quality issues — to get the model training correctly. The fixes span the data pipeline, optimizer loop, attention module, evaluation logic, configuration defaults, and code quality. No new features are proposed; this is purely a defect-resolution effort.

## User Stories

1. As a user, I want `training.sh` to launch training (not inference), so that I can start model training with a single script.
2. As a user, I want the default `--mode` argument to be `"train"`, so that I don't need to remember a flag every time I run the script.
3. As a user, I want the dataset `__getitem__` to return data without blocking on `input()` calls, so that the DataLoader can iterate without human intervention.
4. As a user, I want `CelebDF`, `DFFD`, and `DFDCP` datasets to be constructable, so that I can train on datasets other than FaceForensics++.
5. As a user, I want the optimizer to adjust its learning rate in-place every 10 epochs, so that Adam's momentum buffers are preserved and learning quality doesn't degrade.
6. As a user, I want my configured `--aug-name` augmentation to actually be applied during training, so that data augmentation improves generalization.
7. As a user, I want the test dataset to use `test_augs` rather than `train_augs`, so that evaluation uses consistent deterministic transforms.
8. As a user, I want the `--shuffle` flag to correctly disable shuffling when I pass `False`, so that the test dataloader evaluates deterministically.
9. As a user, I want the RFAM attention module to produce normalized attention weights (summing to 1 per pixel pair), so that gradient flow through the attention mechanism is stable.
10. As a user, I want checkpoints saved when either accuracy OR AUC improves (not only when both do), so that incremental improvements aren't lost.
11. As a user, I want the paired-image lookup in `BaseDataset` to fail gracefully with a clear message when no matching pair exists, so that the error is debuggable.
12. As a user, I want the fake-image membership check in `FFpp` to use a `set` for O(1) lookup, so that dataset construction completes in reasonable time for large datasets.
13. As a user, I want to remove the unused `from tkinter.dnd import Tester` import, so that the codebase doesn't break in headless/server environments.
14. As a user, I want string comparisons (especially `is not` → `!=`) in `inference.py` to use correct Python operators, so that path-dependent logic is reliable.

## Implementation Decisions

### Modules to modify

1. **`src/datasets/base_dataset.py`** — Remove debug `print`/`input` calls (lines 46–49, 56–59). Add error handling for missing paired images in the `__getitem__` loop.

2. **`src/datasets/ff.py`** — Replace list membership check (`in fake_imgs`) with a `set` of paths for O(1) lookup.

3. **`src/datasets/celeb_df.py`**, **`src/datasets/dffd.py`**, **`src/datasets/dfdcp.py`** — Fix `super().__init__()` calls to pass both `fake_root` and `original_root`. These datasets may need a local pair-generation strategy or to accept both roots as parameters.

4. **`src/rgb_frequency_attention_module.py`** — Replace `nn.Sigmoid()` in `layer2` with `nn.Softmax(dim=1)` so that `A_1 + A_2 = 1` per spatial location, producing normalized attention weights.

5. **`src/trainer.py`** — Change checkpoint condition from `best['acc'] < acc and best['auc'] < auc` to `best['acc'] < acc or best['auc'] < auc`. This captures improvements in either metric independently.

6. **`src/main.py`**
   - Lines 59–63: Remove the unconditional overwrite `train_augs = get_augs(name="None", ...)` so the user's `--aug-name` is respected.
   - Line 73: Replace `train_augs` with `test_augs` for the test dataset.
   - Lines 168–170: Replace optimizer recreation with `for g in optimizer.param_groups: g['lr'] /= 2`.
   - Lines 245, 247: Replace `type=bool` with `action='store_true'`/`'store_false'` for `--shuffle`, or use `type=lambda x: x.lower() in ('true', '1', 'yes')`.
   - Line 277: Change default `--mode` to `"train"`.

7. **`src/frequency_aware_cue.py`** — Remove the unused `from tkinter.dnd import Tester` import (line 1).

8. **`src/inference.py`** — Fix line 166 string comparison from `is not` to `!=`.

9. **`training.sh`** — Fix `--mode "inferfence"` to `--mode train`.

### Architectural notes

- `MPSM` (Multiscale Patch Similarity Module) is a plain Python class, not an `nn.Module`. No parameter changes needed; it's stateless between calls.
- RFAM modules are created in `main.py` and stored in the `Trainer`. The Sigmoid→Softmax change is the only attention fix; the forward interface `(U1, U2) → (A1, A2)` stays identical.
- The optimizer-recreation fix is a 2-line change; no new scheduler dependency is introduced.
- Dataset fixes for CelebDF/DFFD/DFDCP may need root-path rethinking since `BaseDataset` requires separate `fake_root` and `original_root` but these datasets use a single `root`. The cleanest approach: have these subclasses override `__getitem__` or accept two root paths. Since only `FFpp` is actively used, these fixes correct the interface without changing the current training path.

## Testing Decisions

### Testing philosophy

- Test external behavior, not implementation details.
- The feedback loop for each fix is: (1) confirm the bug exists with a minimal repro, (2) apply the fix, (3) confirm the bug is gone. Because this is a debugging effort, regression tests at a correct seam are preferred but many of these bugs are at the I/O boundary or configuration layer where the "seam" is the training script itself.

### What should be tested

- **Dataset return values:** `BaseDataset.__getitem__` should return a 5-tuple with correct types and shapes without blocking.
- **RFAM attention normalization:** After Softmax fix, `A1 + A2` should equal `1` across the spatial dimensions (within floating point tolerance).
- **Learning rate schedule:** After the optimizer fix, running 11 epochs should show LR halved at epoch 10 without optimizer re-initialization.
- **Augmentation pipeline:** Passing `--aug-name RaAug` should produce different augmentations; this can be verified by inspecting transform chain.
- **Checkpoint saving:** Both acc-improvement-only and auc-improvement-only scenarios should trigger a save.

### Prior art

No existing test infrastructure exists in this codebase. Tests would be standalone Python scripts or pytest-style assertions. The most impactful test is a short end-to-end smoke test: `python src/main.py --mode train --epochs 2 --batch-size 2` with a tiny fixture dataset — this exercises the full pipeline and catches regressions.

## Out of Scope

- Refactoring the Xception backbone or MPSM module.
- Adding new datasets or data augmentations.
- Changing the loss function or the similarity-loss weighting.
- Switching from CometML to another experiment tracker.
- Adding CI/CD or pre-commit hooks.
- Performance optimization beyond the O(n²) list lookup.

## Further Notes

- The CometML API key (`wJ5nyFWFDl079TRhZEQ6kAE5b`) is hardcoded in `src/main.py:35`. While out of scope for this PRD, users should rotate or externalize this key.
- The `disable_batchnorm` function in `main.py:23-28` is defined but never called. It may be useful for future fine-tuning use cases.
- The `separated_sim_map/` variant (separate similarity losses per scale) contains its own copy of the trainer and MPSM with similar bugs. The fix list here targets the active training path; the separated variant should be updated to match after the main path is verified.
