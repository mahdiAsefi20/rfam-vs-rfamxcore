import torch
import torch.nn.functional as F

from registry import FUSIONS


@FUSIONS.register("mpsm")
class MPSM:
    def __init__(self, k=5):
        self.k = k

    def compute(self, fused_streams):
        weighted = [feat * attn for feat, attn in fused_streams]

        target_h = max(w.shape[-2] for w in weighted)
        target_w = max(w.shape[-1] for w in weighted)

        resized = []
        for w in weighted:
            if w.shape[-2] != target_h or w.shape[-1] != target_w:
                size = (target_h, target_w)
                w = F.interpolate(w, size=size, mode="bilinear", align_corners=False)
            resized.append(w)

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

        similarity_map = similarity.view(b_k, 1, k * k, k * k)
        similarity_map = similarity_map.mean(dim=2).view(b_k, 1, k, k)

        return similarity_map
