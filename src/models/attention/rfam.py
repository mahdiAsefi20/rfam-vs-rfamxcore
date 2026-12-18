import torch
import torch.nn as nn


class _AttentionBlock(nn.Module):
    """Dual-stream attention gate (RFAM low/mid/high).

    Paper-faithful default preserves the channel width through the first
    projection: ``conv1: 2C -> C`` (no bottleneck), then ``conv2: C -> 2``
    3x3 with sigmoid. This keeps full capacity for the A1/A2 maps.

    Ablation flag ``bottleneck_ratio > 1`` squeezes the hidden width to
    ``C // ratio`` (``conv1: 2C -> C//r``, ``conv2: C//r -> 2``) to test
    whether the preserved width is necessary. The ratio must be logged by
    the training entrypoint whenever it differs from 1.
    """

    def __init__(self, in_channels, bottleneck_ratio=1):
        super().__init__()
        if bottleneck_ratio is None:
            bottleneck_ratio = 1
        bottleneck_ratio = int(bottleneck_ratio)
        if bottleneck_ratio < 1:
            raise ValueError(
                f"bottleneck_ratio must be >= 1 (1=preserved width), got {bottleneck_ratio}"
            )
        self.bottleneck_ratio = bottleneck_ratio
        hidden = in_channels if bottleneck_ratio == 1 else max(1, in_channels // bottleneck_ratio)
        self.conv1 = nn.Conv2d(2 * in_channels, hidden, kernel_size=1)
        self.bn = nn.BatchNorm2d(hidden)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(hidden, 2, kernel_size=3, padding=1)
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
