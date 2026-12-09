import warnings

import torch.nn as nn

from registry import LOSSES

#: Default staged consistency trade-off (reference single-stream variant:
#: mid 0.3 / final 0.7). Used when a consistency entry sets levels=staged
#: without explicit mid/high weights. Outer `weight` still scales the total.
DEFAULT_MID_WEIGHT = 0.3
DEFAULT_HIGH_WEIGHT = 0.7

#: Consistency feature levels understood per loss entry (`levels` key).
#: - "high" (default): high-level semantic slice only (feat_high_v1/v2 when
#:   the Detector exposes it, else full feat_v1/v2 fallback).
#: - "mid": mid-level slice only (feat_mid_v1/v2, else full fallback).
#: - "full": legacy full multi-scale vector (feat_v1/v2).
#: - "staged": weighted mid+high (mid_weight/high_weight, defaults 0.3/0.7).
CONSISTENCY_LEVELS = ("high", "mid", "full", "staged")


class LossComposite(nn.Module):
    def __init__(self, loss_configs):
        super().__init__()
        self.loss_modules = nn.ModuleDict()
        self.loss_weights = {}
        self.consistency_cfg = {}

        for config in loss_configs:
            name = config.pop("name")
            weight = config.pop("weight")
            # Consistency routing keys are composite-level (not loss-fn args):
            # pop before constructing so Registry loss ctors stay unchanged.
            levels = config.pop("levels", "high" if name.startswith("consistency_") else None)
            mid_weight = config.pop("mid_weight", DEFAULT_MID_WEIGHT)
            high_weight = config.pop("high_weight", DEFAULT_HIGH_WEIGHT)
            cls = LOSSES.get(name)
            loss_fn = cls(**config)
            self.loss_modules[name] = loss_fn
            self.loss_weights[name] = weight
            if name.startswith("consistency_"):
                if levels not in CONSISTENCY_LEVELS:
                    raise ValueError(
                        f"Unknown consistency levels={levels!r} for {name!r}: expected one of "
                        f"{list(CONSISTENCY_LEVELS)}."
                    )
                self.consistency_cfg[name] = {
                    "levels": levels,
                    "mid_weight": float(mid_weight),
                    "high_weight": float(high_weight),
                }

    def forward(self, model_output, labels, training=True):
        total = 0.0
        loss_dict = {}

        for name, loss_fn in self.loss_modules.items():
            if not training and name.startswith("consistency_"):
                continue
            loss = self._compute_loss(name, loss_fn, model_output, labels)
            if loss is not None:
                weighted = self.loss_weights[name] * loss
                total = total + weighted
                loss_dict[name] = loss
                # Optional per-term breakdown (e.g. a composite consistency
                # loss exposing `last_terms`), so the mechanism can be checked
                # per epoch instead of trusting a single scalar.
                for term_name, term_value in getattr(loss_fn, "last_terms", {}).items():
                    loss_dict[f"{name}_{term_name}"] = term_value

        return total, loss_dict

    @staticmethod
    def _level_pair(model_output, prefix):
        v1, v2 = f"{prefix}_v1", f"{prefix}_v2"
        if v1 in model_output and v2 in model_output:
            return model_output[v1], model_output[v2]
        return None

    def _consistency_loss(self, name, loss_fn, model_output):
        cfg = self.consistency_cfg.get(name, {"levels": "high"})
        levels = cfg.get("levels", "high")
        if levels == "full":
            pair = self._level_pair(model_output, "feat")
            return loss_fn(*pair) if pair is not None else None
        if levels == "mid":
            pair = self._level_pair(model_output, "feat_mid")
            if pair is None:
                pair = self._level_pair(model_output, "feat")
                if pair is not None:
                    warnings.warn(
                        f"consistency levels='mid' requested but level features absent; "
                        f"falling back to full vector for {name!r}.",
                        UserWarning,
                        stacklevel=3,
                    )
            return loss_fn(*pair) if pair is not None else None
        if levels == "staged":
            mid = self._level_pair(model_output, "feat_mid")
            high = self._level_pair(model_output, "feat_high")
            if mid is None or high is None:
                pair = self._level_pair(model_output, "feat")
                if pair is not None:
                    warnings.warn(
                        f"consistency levels='staged' requested but level features absent; "
                        f"falling back to full vector for {name!r}.",
                        UserWarning,
                        stacklevel=3,
                    )
                return loss_fn(*pair) if pair is not None else None
            mid_w = cfg.get("mid_weight", DEFAULT_MID_WEIGHT)
            high_w = cfg.get("high_weight", DEFAULT_HIGH_WEIGHT)
            return mid_w * loss_fn(*mid) + high_w * loss_fn(*high)
        # Default "high": high slice when exposed, else full fallback so old
        # manually-crafted outputs (feat_v1/v2 only) behave as before.
        pair = self._level_pair(model_output, "feat_high")
        if pair is None:
            pair = self._level_pair(model_output, "feat")
            if pair is not None:
                warnings.warn(
                    f"consistency levels='high' requested but level features absent; "
                    f"falling back to full vector for {name!r}.",
                    UserWarning,
                    stacklevel=3,
                )
        return loss_fn(*pair) if pair is not None else None

    def _compute_loss(self, name, loss_fn, model_output, labels):
        if name in ("ce", "focal"):
            return loss_fn(model_output["logits"], labels)

        if name == "similarity_mse":
            if "pred_sim" not in model_output or "gt_sim" not in model_output:
                return None
            return loss_fn(model_output["pred_sim"], model_output["gt_sim"])

        if name.startswith("consistency_"):
            return self._consistency_loss(name, loss_fn, model_output)

        return None
