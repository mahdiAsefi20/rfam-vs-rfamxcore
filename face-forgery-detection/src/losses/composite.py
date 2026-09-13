import torch.nn as nn

from registry import LOSSES


class LossComposite(nn.Module):
    def __init__(self, loss_configs):
        super().__init__()
        self.loss_modules = nn.ModuleDict()
        self.loss_weights = {}

        for config in loss_configs:
            name = config.pop("name")
            weight = config.pop("weight")
            cls = LOSSES.get(name)
            loss_fn = cls(**config)
            self.loss_modules[name] = loss_fn
            self.loss_weights[name] = weight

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

        return total, loss_dict

    @staticmethod
    def _compute_loss(name, loss_fn, model_output, labels):
        if name in ("ce", "focal"):
            return loss_fn(model_output["logits"], labels)

        if name == "similarity_mse":
            if "pred_sim" not in model_output or "gt_sim" not in model_output:
                return None
            return loss_fn(model_output["pred_sim"], model_output["gt_sim"])

        if name.startswith("consistency_"):
            if "feat_v1" not in model_output or "feat_v2" not in model_output:
                return None
            return loss_fn(model_output["feat_v1"], model_output["feat_v2"])

        return None
