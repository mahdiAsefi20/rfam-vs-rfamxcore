import torch
import torch.nn.functional as F

from registry import FUSIONS


@FUSIONS.register("mpsm")
class MPSM:
    def __init__(self, k=5):
        self.k = k

    @staticmethod
    def _pooled(streams_subset):
        """Same per-level pooling as ConcatFusion so consistency losses see
        the same mid/high feature slices regardless of the fusion head."""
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
        """Pooled mid/high level features for the consistency losses."""
        if len(fused_streams) == 6:
            return {
                "low": self._pooled(fused_streams[0:2]),
                "mid": self._pooled(fused_streams[2:4]),
                "high": self._pooled(fused_streams[4:6]),
            }
        return {"high": self.compute(fused_streams).flatten(1)}

    def compute(self, fused_streams):
        """Compute the paper's multi-scale patch similarity map (RFAM Eq. 6-10).

        fused_streams: an even number of ``(feature, attention)`` tuples, one
        pair per scale, ordered as ``(U1_low, A1_low), (U2_low, A2_low),
        (U1_mid, A1_mid), (U2_mid, A2_mid), (U1_high, A1_high), (U2_high, A2_high)``.

        1. Per-scale fusion ``U~ = A1*U1 + A2*U2`` (Eq. 6).
        2. All but the last (deepest) fused maps are resized DOWN to that map's
           spatial size (bilinear; the reference implementation uses bicubic),
           then channel-concatenated (Eq. 6-7).
        3. The map is partitioned into k x k patches (zero-padding non-divisible
           edges), flattened, L2-normalized and pairwise cosine similarity is
           computed via bmm, scaled to [0, 1] via ``(sim+1)/2`` (Eq. 7).

        Returns the FULL ``[B, k*k, k*k]`` map — no row-mean, no diagonal removal.
        """
        if len(fused_streams) % 2 != 0:
            msg = "fused_streams must contain an even number of (feature, attention) tuples"
            raise ValueError(msg)

        fused = []
        for i in range(0, len(fused_streams), 2):
            u1, a1 = fused_streams[i]
            u2, a2 = fused_streams[i + 1]
            fused.append(u1 * a1 + u2 * a2)

        target = fused[-1]
        size = (target.shape[-2], target.shape[-1])
        resized = []
        for u in fused:
            if u.shape[-2] != size[0] or u.shape[-1] != size[1]:
                u = F.interpolate(u, size=size, mode="bilinear", align_corners=False)
            resized.append(u)
        concat = torch.cat(resized, dim=1)

        b, c, h, w = concat.shape
        k = self.k

        patch_h = (h + k - 1) // k
        patch_w = (w + k - 1) // k

        pad_h = patch_h * k - h
        pad_w = patch_w * k - w
        if pad_h > 0 or pad_w > 0:
            concat = F.pad(concat, (0, pad_w, 0, pad_h))

        patches = concat.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()

        b_k, k1, k2, c_p, ph, pw = patches.shape
        patches_flat = patches.reshape(b_k, k1 * k2, c_p * ph * pw)

        normalized = F.normalize(patches_flat, p=2, dim=-1)
        similarity = torch.bmm(normalized, normalized.transpose(1, 2))
        similarity = (similarity + 1) / 2

        return similarity.view(b_k, k * k, k * k)
