import os
from collections import defaultdict

import torch
from torch.utils.data import Sampler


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
