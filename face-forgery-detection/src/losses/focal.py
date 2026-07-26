import torch
import torch.nn as nn
import torch.nn.functional as F

from registry import LOSSES


@LOSSES.register("focal")
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, real_weight=4.0, fake_weight=1.0):
        super().__init__()
        self.gamma = gamma
        self.real_weight = real_weight
        self.fake_weight = fake_weight

    def forward(self, logits, labels):
        weight = torch.tensor(
            [self.real_weight, self.fake_weight],
            dtype=torch.float,
            device=logits.device,
        )
        ce = F.cross_entropy(logits, labels, weight=weight, reduction="none")
        pt = torch.exp(-ce)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()
