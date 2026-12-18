"""Exponential moving average of model weights (opportunity #10).

Cheap (one extra parameter copy, one update per optimizer step) and it
smooths checkpoint-to-checkpoint variance without changing the inference
graph.  The decay follows the standard warm-up
``min(decay, (1 + updates) / (10 + updates))`` so early updates are not frozen
at their random initialisation.
"""

import copy

import torch


class ModelEMA:
    def __init__(self, model, decay=0.999, updates=0):
        if not 0.0 <= float(decay) <= 1.0:
            raise ValueError(f"EMA decay must be in [0, 1], got {decay!r}")
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.updates = int(updates)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state = self.ema.state_dict()
        for key, param in model.state_dict().items():
            target = ema_state[key]
            if target.dtype.is_floating_point:
                target.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
            else:
                target.copy_(param)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state_dict):
        self.ema.load_state_dict(state_dict)

    def to(self, device):
        self.ema.to(device)
        return self

    @torch.no_grad()
    def copy_to(self, model):
        model.load_state_dict(self.ema.state_dict())
