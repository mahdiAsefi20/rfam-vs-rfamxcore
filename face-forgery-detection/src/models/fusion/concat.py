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

    @staticmethod
    def _pooled(streams_subset):
        weighted = [feat * attn for feat, attn in streams_subset]
        target_h = max(w.shape[-2] for w in weighted)
        target_w = max(w.shape[-1] for w in weighted)
        pooled = []
        for w in weighted:
            if w.shape[-2] != target_h or w.shape[-1] != target_w:
                size = (target_h, target_w)
                w = F.interpolate(w, size=size, mode="bilinear", align_corners=False)
            pooled.append(w.mean(dim=[-2, -1]))
        return torch.cat(pooled, dim=1)

    def compute_levels(self, fused_streams):
        """Pooled features per semantic level for staged consistency.

        For the dual-stream hybrid (6 tuples: low x2, mid x2, high x2, as
        produced by ``Detector._process_dual_stream``) returns ``{"low",
        "mid", "high"}`` where each entry pools+concats only that level's
        pair with the same weighting/pooling as :meth:`compute`. ``compute``
        output equals ``cat([low, mid, high])`` up to the cross-level resize
        (levels pool at their native resolution; the full vector upsamples
        small maps to the largest).

        For any other stream count (generic/ablation use) returns
        ``{"high": compute(streams)}`` so callers can fall back to the full
        vector as the high-level slice.
        """
        if len(fused_streams) == 6:
            return {
                "low": self._pooled(fused_streams[0:2]),
                "mid": self._pooled(fused_streams[2:4]),
                "high": self._pooled(fused_streams[4:6]),
            }
        return {"high": self.compute(fused_streams)}
