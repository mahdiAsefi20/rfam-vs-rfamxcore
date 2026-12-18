import os
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Sampler


def seed_everything(seed):
    """Seed the global RNGs so a run is repeatable.

    ``None`` keeps the historical unseeded behaviour (every run before Phase C
    used it). An integer seeds python, numpy, torch, and CUDA, which also fixes
    the training sampler order because ``StratifiedBatchSampler`` falls back to
    the global RNG when its own ``seed`` is None.
    """
    if seed is None:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class AverageMeterDict:
    def __init__(self):
        self._meters = {}

    def update(self, metrics, n=1):
        for key, val in metrics.items():
            if key not in self._meters:
                self._meters[key] = AverageMeter()
            self._meters[key].update(val, n)

    def avg(self, key):
        if key not in self._meters:
            return 0.0
        return self._meters[key].avg

    def state_dict(self):
        return {key: m.avg for key, m in self._meters.items()}

    def reset(self):
        for m in self._meters.values():
            m.reset()


class EarlyStopping:
    def __init__(self, patience=5, mode="max"):
        self.patience = patience
        self.mode = mode
        self.counter = 0
        self.best = None
        self.should_stop = False

    def __call__(self, value):
        if self.best is None:
            self.best = value
            self.counter = 0
            return
        improved = (self.mode == "max" and value > self.best) or (
            self.mode == "min" and value < self.best
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def mean_feature_norm(model_output):
    """Mean per-sample L2 norm of the classification features.

    Prefers the doubled-view fused features (feat_v1/feat_v2), then the
    single fused vector (feat), then the RFAM similarity map (pred_sim),
    then logits as a last resort. Returns a python float; 0.0 when no
    feature tensor is present.
    """
    import torch as _torch

    candidates = []
    if "feat_v1" in model_output and "feat_v2" in model_output:
        candidates = [model_output["feat_v1"], model_output["feat_v2"]]
    elif "feat" in model_output:
        candidates = [model_output["feat"]]
    elif "pred_sim" in model_output:
        candidates = [model_output["pred_sim"]]
    elif "logits" in model_output:
        candidates = [model_output["logits"]]
    if not candidates:
        return 0.0
    norms = []
    with _torch.no_grad():
        for t in candidates:
            flat = t.detach().reshape(t.shape[0], -1).float()
            norms.append(flat.norm(p=2, dim=1).mean().item())
    return float(sum(norms) / len(norms))


def format_epoch_summary(tag, epoch, loss, acc, auc, gap_metrics, feat_norm, elapsed):
    """One-line epoch summary shared by both trainers.

    ``tag`` is "Epoch" (train) or "Val" (validate); gap metrics follow the
    existing gap/TDR logging style with feat_norm alongside.
    """
    return (
        f"{tag} {epoch+1} done  |  "
        f"loss={loss:.4f}  "
        f"acc={acc:.4f}  "
        f"auc={auc:.4f}  "
        f"feat_norm={feat_norm:.4f}  "
        f"gap={gap_metrics['gap']:.4f}  "
        f"(fake|real={gap_metrics['p_fake_given_real']:.3f} "
        f"fake|fake={gap_metrics['p_fake_given_fake']:.3f})  "
        f"time={elapsed:.0f}s"
    )


def load_checkpoint(path):
    return torch.load(path, weights_only=False)


class StratifiedBatchSampler(Sampler):
    def __init__(self, labels, batch_size, drop_last=True, seed=None):
        self.batch_size = batch_size
        self.drop_last = drop_last
        #: Fixed seed for deterministic (validation) ordering. None keeps the
        #: per-epoch random ordering used for training.
        self.seed = seed
        self.label_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            self.label_to_indices[int(label)].append(idx)
        self.num_classes = len(self.label_to_indices)
        self.samples_per_class = batch_size // self.num_classes
        self._num_batches = self._compute_num_batches()

    def _compute_num_batches(self):
        min_class_count = min(len(v) for v in self.label_to_indices.values())
        num_full_batches = min_class_count // self.samples_per_class
        if self.drop_last:
            return num_full_batches
        has_remainder = any(
            len(indices) % self.samples_per_class != 0
            for indices in self.label_to_indices.values()
        )
        return num_full_batches + (1 if has_remainder else 0)

    def __len__(self):
        return self._num_batches

    def __iter__(self):
        # A fresh generator per epoch: a fixed seed yields the identical
        # ordering every epoch (validation), None stays random (training).
        gen = None
        if self.seed is not None:
            gen = torch.Generator()
            gen.manual_seed(self.seed)
        per_class = {}
        for c, indices in self.label_to_indices.items():
            perm = torch.randperm(len(indices), generator=gen).tolist()
            per_class[c] = [indices[i] for i in perm]

        batches = []
        while all(len(per_class[c]) >= self.samples_per_class for c in per_class):
            batch = []
            for c in sorted(per_class.keys()):
                batch.extend(per_class[c][:self.samples_per_class])
                per_class[c] = per_class[c][self.samples_per_class:]
            batches.append(batch)

        if not self.drop_last and batches:
            remainder = []
            for c in sorted(per_class.keys()):
                remainder.extend(per_class[c])
            if remainder:
                for i in range(0, len(remainder), self.batch_size):
                    batches.append(remainder[i:i + self.batch_size])

        # Unseeded (training): reshuffle batch order every epoch. Fixed-seed
        # (validation): keep construction order — stratified full batches
        # first, remainder tail last — so logs never lead with fake-only
        # batches and the order is identical every epoch.
        if self.seed is None:
            random_order = torch.randperm(len(batches), generator=gen).tolist()
        else:
            random_order = list(range(len(batches)))
        for i in random_order:
            yield batches[i]
