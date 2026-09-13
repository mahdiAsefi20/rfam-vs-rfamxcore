import torch.nn as nn

from models.attention.rfam import _AttentionBlock
from models.fusion.mpsm import MPSM


class Detector(nn.Module):
    def __init__(self, backbone, fusion, mode="rfam_core", num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.fusion = fusion
        self.mode = mode

        self.rfam_low = _AttentionBlock(728)
        self.rfam_mid = _AttentionBlock(728)
        self.rfam_high = _AttentionBlock(2048)

        head_in = self._compute_head_in()
        self.head = nn.Linear(head_in, num_classes)

    def _compute_head_in(self):
        if isinstance(self.fusion, MPSM):
            k = self.fusion.k
            return k * k * k * k
        return 2 * (728 + 728 + 2048)

    def _process_dual_stream(self, rgb, freq):
        u1_low = self.backbone.block_1(rgb)
        u2_low = self.backbone.block_1(freq)

        a1_low, a2_low = self.rfam_low(u1_low, u2_low)
        u1_mid = self.backbone.block_2(u1_low * a1_low)
        u2_mid = self.backbone.block_2(u2_low * a2_low)

        a1_mid, a2_mid = self.rfam_mid(u1_mid, u2_mid)
        u1_high = self.backbone.block_3(u1_mid * a1_mid)
        u2_high = self.backbone.block_3(u2_mid * a2_mid)

        a1_high, a2_high = self.rfam_high(u1_high, u2_high)

        streams = [
            (u1_low, a1_low), (u2_low, a2_low),
            (u1_mid, a1_mid), (u2_mid, a2_mid),
            (u1_high, a1_high), (u2_high, a2_high),
        ]
        return streams

    def forward_rfam(self, rgb, freq):
        streams = self._process_dual_stream(rgb, freq)
        pred_sim = self.fusion.compute(streams)
        b = pred_sim.shape[0]
        logits = self.head(pred_sim.view(b, -1))
        return {"logits": logits, "pred_sim": pred_sim}

    def forward_rfam_core(self, rgb, freq, doubled=True):
        streams = self._process_dual_stream(rgb, freq)
        feat = self.fusion.compute(streams)
        if not doubled:
            # Eval / single-view / odd batch: one logit row per input, no
            # view-splitting. feat_v1/v2 alias the full batch so the keys stay
            # present and the consistency loss (if evaluated) is trivially 0
            # instead of pairing unrelated samples.
            logits = self.head(feat)
            return {"logits": logits, "feat_v1": feat, "feat_v2": feat}
        even_size = feat.shape[0] - (feat.shape[0] % 2)
        feat = feat[:even_size]
        split = even_size // 2
        logits = self.head(feat)
        feat_v1 = feat[:split]
        feat_v2 = feat[split:]
        return {"logits": logits, "feat_v1": feat_v1, "feat_v2": feat_v2}

    def forward(self, rgb, freq, doubled=True):
        if self.mode == "rfam":
            return self.forward_rfam(rgb, freq)
        return self.forward_rfam_core(rgb, freq, doubled=doubled)
