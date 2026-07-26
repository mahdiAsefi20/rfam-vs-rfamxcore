import torch
import torch.nn as nn

from registry import LOSSES


@LOSSES.register("ce")
class WeightedCELoss(nn.Module):
    def __init__(self, real_weight=4.0, fake_weight=1.0):
        super().__init__()
        self.real_weight = real_weight
        self.fake_weight = fake_weight

    def forward(self, logits, labels):
        weight = torch.tensor([self.real_weight, self.fake_weight], dtype=torch.float, device=logits.device)
        return nn.functional.cross_entropy(logits, labels, weight=weight)
