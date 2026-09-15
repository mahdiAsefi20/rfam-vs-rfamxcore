"""Shared stub backbone for fast Detector unit tests (no 299px Xception)."""

import torch.nn as nn


class StubBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 728, 1)
        self.c2 = nn.Conv2d(728, 728, 1)
        self.c3 = nn.Conv2d(728, 2048, 1)

    def block_1(self, x):
        return self.c1(x)

    def block_2(self, x):
        return self.c2(x)

    def block_3(self, x):
        return self.c3(x)
