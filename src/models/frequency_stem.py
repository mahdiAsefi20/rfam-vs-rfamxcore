"""Small learnable high-pass filter bank for the frequency stream.

The fixed triangular DCT mask is a strong prior but it is data- and
resolution-agnostic.  A 3x3 depthwise convolution initialized with SRM-style
high-pass kernels lets the network refine that prior while adding essentially
no parameters.  It runs on the standardized frequency residual, before the
shared Xception stem.
"""

import torch
import torch.nn as nn

#: Classic SRM high-pass kernels (3x3), one per input channel.
SRM_KERNELS = (
    ((0.0, 0.0, 0.0), (0.0, -1.0, 1.0), (0.0, 0.0, 0.0)),
    ((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0)),
    ((-1.0, 2.0, -1.0), (2.0, -4.0, 2.0), (-1.0, 2.0, -1.0)),
)


class FrequencyFilterBank(nn.Module):
    def __init__(self, learnable=True, normalize_init=True):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=False)
        with torch.no_grad():
            for c, kernel in enumerate(SRM_KERNELS):
                w = torch.tensor(kernel, dtype=self.conv.weight.dtype)
                if normalize_init:
                    w = w / w.abs().sum().clamp_min(1e-6)
                self.conv.weight[c, 0].copy_(w)
        self.conv.weight.requires_grad_(bool(learnable))

    def forward(self, x):
        return self.conv(x)
