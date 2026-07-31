import torch.nn as nn
from torch.nn import functional as F  # noqa: N812

from registry import LOSSES


@LOSSES.register("consistency_cos")
class ConsistencyCosLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, feat_v1, feat_v2):
        feat_v1 = F.normalize(feat_v1, dim=1)
        feat_v2 = F.normalize(feat_v2, dim=1)
        cos_sim = (feat_v1 * feat_v2).sum(dim=1)
        return ((1.0 - cos_sim).pow(2)).mean()


@LOSSES.register("consistency_l1")
class ConsistencyL1Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, feat_v1, feat_v2):
        return self.l1(feat_v1, feat_v2)


@LOSSES.register("consistency_l2")
class ConsistencyL2Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l2 = nn.MSELoss()

    def forward(self, feat_v1, feat_v2):
        return self.l2(feat_v1, feat_v2)
