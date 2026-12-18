import torch.nn as nn

from models.attention.rfam import _AttentionBlock
from models.fusion.mpsm import MPSM


class Detector(nn.Module):
    def __init__(self, backbone, fusion, mode="rfam_core", num_classes=2,
                 attention_bottleneck_ratio=1, frequency_stem=None):
        super().__init__()
        self.backbone = backbone
        self.fusion = fusion
        self.mode = mode
        # Paper-faithful default (1) preserves attention width; >1 enables the
        # bottleneck ablation (see _AttentionBlock). Wired from
        # config `attention.bottleneck_ratio`.
        self.attention_bottleneck_ratio = attention_bottleneck_ratio
        # Optional learnable SRM-style filter bank on the standardized
        # frequency residual (opportunity #3).
        self.frequency_stem = frequency_stem

        self.rfam_low = _AttentionBlock(728, bottleneck_ratio=attention_bottleneck_ratio)
        self.rfam_mid = _AttentionBlock(728, bottleneck_ratio=attention_bottleneck_ratio)
        self.rfam_high = _AttentionBlock(2048, bottleneck_ratio=attention_bottleneck_ratio)

        head_in = self._compute_head_in()
        self.head = nn.Linear(head_in, num_classes)

    def _compute_head_in(self):
        if isinstance(self.fusion, MPSM):
            k = self.fusion.k
            return k * k * k * k
        return 2 * (728 + 728 + 2048)

    def _process_dual_stream(self, rgb, freq):
        if self.frequency_stem is not None:
            freq = self.frequency_stem(freq)
        set_stream = getattr(self.backbone, "set_stream", None)
        if callable(set_stream):
            set_stream("rgb")
        u1_low = self.backbone.block_1(rgb)
        if callable(set_stream):
            set_stream("freq")
        u2_low = self.backbone.block_1(freq)

        a1_low, a2_low = self.rfam_low(u1_low, u2_low)
        if callable(set_stream):
            set_stream("rgb")
        u1_mid = self.backbone.block_2(u1_low * a1_low)
        if callable(set_stream):
            set_stream("freq")
        u2_mid = self.backbone.block_2(u2_low * a2_low)

        a1_mid, a2_mid = self.rfam_mid(u1_mid, u2_mid)
        if callable(set_stream):
            set_stream("rgb")
        u1_high = self.backbone.block_3(u1_mid * a1_mid)
        if callable(set_stream):
            set_stream("freq")
        u2_high = self.backbone.block_3(u2_mid * a2_mid)
        if callable(set_stream):
            set_stream("rgb")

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

    def _level_features(self, streams):
        """High/mid pooled features for consistency (native resolution).

        Prefers ``fusion.compute_levels`` when available (ConcatFusion).
        Returns dict with "mid"/"high" keys (each [B, D_level]) or {} when
        unavailable -- the loss composite then falls back to the full fused
        vector, so old fusions behave as before.
        """
        compute_levels = getattr(self.fusion, "compute_levels", None)
        if callable(compute_levels):
            try:
                levels = compute_levels(streams)
                if "mid" in levels and "high" in levels:
                    return {"mid": levels["mid"], "high": levels["high"]}
                if "high" in levels:
                    return {"high": levels["high"]}
            except Exception:
                pass
        return {}

    def forward_rfam_core(self, rgb, freq, doubled=True):
        streams = self._process_dual_stream(rgb, freq)
        raw = self.fusion.compute(streams)
        is_mpsm = isinstance(self.fusion, MPSM)
        if is_mpsm:
            # MPSM returns the [B, k*k, k*k] patch-similarity map; the linear
            # head consumes its flattened vector (paper-faithful MPSM head).
            pred_sim_full = raw
            feat = raw.flatten(1)
        else:
            pred_sim_full = None
            feat = raw
        levels = self._level_features(streams)
        feat_mid = levels.get("mid", None)
        feat_high = levels.get("high", None)
        if not doubled:
            # Eval / single-view / odd batch: one logit row per input, no
            # view-splitting. feat_v1/v2 alias the full batch so the keys stay
            # present and the consistency loss (if evaluated) is trivially 0
            # instead of pairing unrelated samples. High/mid aliases follow
            # the same rule so high-only consistency is also trivially 0.
            logits = self.head(feat)
            out = {"logits": logits, "feat_v1": feat, "feat_v2": feat}
            if pred_sim_full is not None:
                out["pred_sim"] = pred_sim_full
            if feat_mid is not None:
                out["feat_mid_v1"] = feat_mid
                out["feat_mid_v2"] = feat_mid
            if feat_high is not None:
                out["feat_high_v1"] = feat_high
                out["feat_high_v2"] = feat_high
            return out
        even_size = feat.shape[0] - (feat.shape[0] % 2)
        # Doubled train batches are even by construction (the trainer
        # concatenates two equal view halves), so this truncation is a no-op
        # there; it is scoped to this doubled branch only. The single path
        # (doubled=False) above never truncates — one logit row per input.
        assert even_size % 2 == 0
        feat = feat[:even_size]
        if pred_sim_full is not None:
            pred_sim_full = pred_sim_full[:even_size]
        if feat_mid is not None:
            feat_mid = feat_mid[:even_size]
        if feat_high is not None:
            feat_high = feat_high[:even_size]
        split = even_size // 2
        logits = self.head(feat)
        feat_v1 = feat[:split]
        feat_v2 = feat[split:]
        out = {"logits": logits, "feat_v1": feat_v1, "feat_v2": feat_v2}
        if pred_sim_full is not None:
            out["pred_sim"] = pred_sim_full
        if feat_mid is not None:
            out["feat_mid_v1"] = feat_mid[:split]
            out["feat_mid_v2"] = feat_mid[split:]
        if feat_high is not None:
            out["feat_high_v1"] = feat_high[:split]
            out["feat_high_v2"] = feat_high[split:]
        return out

    def forward(self, rgb, freq, doubled=True):
        if self.mode == "rfam":
            return self.forward_rfam(rgb, freq)
        return self.forward_rfam_core(rgb, freq, doubled=doubled)
