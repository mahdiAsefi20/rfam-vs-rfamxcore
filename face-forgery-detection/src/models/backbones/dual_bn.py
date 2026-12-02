"""Per-stream BatchNorm for the dual-stream detector.

RGB pixels and the signed frequency residual have different first/second
moments.  Sharing one BatchNorm lets the running statistics track a mixture of
both distributions, so the frequency branch is normalized against the wrong
reference.  ``DualBatchNorm2d`` keeps one BN bank per stream while sharing all
convolutions, and the backbone selects the bank with ``set_stream``.
"""

import torch.nn as nn


class DualBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.rgb = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats,
        )
        self.freq = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine,
            track_running_stats=track_running_stats,
        )
        self._stream = "rgb"

    def set_stream(self, stream):
        if stream not in ("rgb", "freq"):
            raise ValueError(f"unknown BN stream {stream!r}")
        self._stream = stream
        return self

    @property
    def stream(self):
        return self._stream

    def forward(self, x):
        return (self.freq if self._stream == "freq" else self.rgb)(x)

    def load_from_single(self, bn):
        """Seed both banks from a standard BatchNorm (e.g. pretrained stages)."""
        self.rgb.load_state_dict(bn.state_dict())
        self.freq.load_state_dict(bn.state_dict())
        return self


def convert_to_dual_bn(module):
    """Replace every direct ``BatchNorm2d`` child with a dual-bank version.

    Walks recursively.  Convolution weights are untouched; both BN banks start
    from the source statistics so RGB behaviour is unchanged at step zero.
    Returns the (possibly new) module.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            dual = DualBatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            dual.load_from_single(child)
            setattr(module, name, dual)
        else:
            convert_to_dual_bn(child)
    return module


def iter_bn_banks(module):
    """Yield the underlying single-stream BNs for freezing/statistics."""
    for sub in module.modules():
        if isinstance(sub, DualBatchNorm2d):
            yield sub.rgb
            yield sub.freq
