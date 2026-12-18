import torch.nn as nn
import torch.nn.functional as F

from registry import BACKBONES

try:
    import timm

    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False


@BACKBONES.register("timm")
class TimmBackbone(nn.Module):
    def __init__(
        self,
        model_name,
        fc_in_features,
        num_classes=2,
        pretrained=True,
        return_tuple=False,
    ):
        super().__init__()
        if not _TIMM_AVAILABLE:
            raise ImportError("timm is not installed. Install it with: pip install timm")
        self.model_name = model_name
        self.return_tuple = return_tuple
        self.features = timm.create_model(
            model_name, pretrained=pretrained, features_only=True
        )
        self.fc = nn.Linear(fc_in_features, num_classes)

    def forward(self, x):
        feats = self.features(x)
        x = feats[-1]
        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return self.fc(x)

    def _get_feat(self, x, idx):
        feats = self.features(x)
        if idx < len(feats):
            return feats[idx]
        return feats[-1]

    def block_1(self, x):
        return self._get_feat(x, 0)

    def block_2(self, x):
        return self._get_feat(x, min(1, len(self.features(x)) - 1))

    def block_3(self, x):
        return self._get_feat(x, min(2, len(self.features(x)) - 1))

    def block_4(self, x):
        feats = self.features(x)
        x = feats[-1]
        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        y = self.fc(x)
        if self.return_tuple:
            return x, y
        return y
