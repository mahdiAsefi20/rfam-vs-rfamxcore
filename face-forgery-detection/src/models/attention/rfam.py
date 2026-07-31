import torch
import torch.nn as nn


class _AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * in_channels, in_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels, 2, kernel_size=3, padding=1)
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
