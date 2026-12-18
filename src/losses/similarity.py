import torch.nn as nn

from registry import LOSSES


@LOSSES.register("similarity_mse")
class SimilarityMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred_sim, gt_sim):
        return self.mse(pred_sim, gt_sim)
