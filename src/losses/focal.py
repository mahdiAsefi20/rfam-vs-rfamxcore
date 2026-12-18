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
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        focal_weight = (1.0 - pt) ** self.gamma
        class_weight = torch.tensor(
            [self.real_weight, self.fake_weight],
            dtype=ce.dtype,
            device=logits.device,
        )[labels]
        return (focal_weight * ce * class_weight).mean()
