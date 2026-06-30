import torch
import torch.nn as nn

from registry import ATTENTIONS


class _AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels, 2, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, U_1, U_2):  # noqa: N803
        U = torch.cat((U_1, U_2), dim=1)  # noqa: N806
        out = self.conv1(U)
        out = self.bn(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.sigmoid(out)
        A_1, A_2 = torch.split(out, 1, dim=1)  # noqa: N806
        return A_1, A_2  # noqa: N806


@ATTENTIONS.register("rfam")
class RFAM(nn.Module):
    def __init__(self, in_channels, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.scales = nn.ModuleList([
            _AttentionBlock(in_channels) for _ in range(num_scales)
        ])

    def forward(self, U_1, U_2):  # noqa: N803
        return self.scales[0](U_1, U_2)
