import os

import torch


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
