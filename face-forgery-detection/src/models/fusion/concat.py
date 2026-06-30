import torch
import torch.nn.functional as F

from registry import FUSIONS


@FUSIONS.register("concat")
class ConcatFusion:
    def compute(self, fused_streams):
        weighted = [feat * attn for feat, attn in fused_streams]

        target_h = max(w.shape[-2] for w in weighted)
        target_w = max(w.shape[-1] for w in weighted)

        pooled = []
        for w in weighted:
            if w.shape[-2] != target_h or w.shape[-1] != target_w:
                size = (target_h, target_w)
                w = F.interpolate(w, size=size, mode="bilinear", align_corners=False)
            pooled.append(w.mean(dim=[-2, -1]))

        return torch.cat(pooled, dim=1)
