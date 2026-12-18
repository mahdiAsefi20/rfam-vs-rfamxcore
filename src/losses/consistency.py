import math

import torch
import torch.nn as nn
from torch.nn import functional as F  # noqa: N812

from registry import LOSSES


@LOSSES.register("consistency_cos")
class ConsistencyCosLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, feat_v1, feat_v2):
        feat_v1 = F.normalize(feat_v1, dim=1)
        feat_v2 = F.normalize(feat_v2, dim=1)
        cos_sim = (feat_v1 * feat_v2).sum(dim=1)
        return ((1.0 - cos_sim).pow(2)).mean()


@LOSSES.register("consistency_l1")
class ConsistencyL1Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, feat_v1, feat_v2):
        return self.l1(feat_v1, feat_v2)


@LOSSES.register("consistency_l2")
class ConsistencyL2Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l2 = nn.MSELoss()

    def forward(self, feat_v1, feat_v2):
        return self.l2(feat_v1, feat_v2)


@LOSSES.register("consistency_vicreg")
class ConsistencyVICRegLoss(nn.Module):
    """VICReg-style invariance/variance/covariance on a frozen projection.

    The cosine loss is ~0 when the two augmented views already agree (the
    measured view-pair cosine is 0.83 on mid and 0.99 on high), so its gradient
    carries little signal. This loss keeps the invariance pressure but also
    penalises a collapsed projection (variance) and redundant dimensions
    (covariance), which is what a projection can be degenerate in without any
    visible change in cosine.

    The projection is a frozen random matrix, not a learned expander, because
    the optimizer is built from ``model.parameters()``: a linear layer living
    inside a loss module would never be updated. It is created lazily per input
    dimension and cached, seeded from ``seed + in_dim`` so two runs and two
    feature levels get reproducible, distinct matrices.

    Scale: features are projected, then centred and divided by a *detached*
    batch standard deviation before the variance/covariance terms. Without
    this, feature norms of 0.8 (high) and 7.6 (low) would either saturate the
    hinge at zero or ask the classifier's features to grow by 5x, in both cases
    disconnecting the term from what it is meant to measure. Invariance is
    computed on L2-normalised projections scaled by ``sqrt(proj_dim)``, so it
    is O(1) and comparable with the cosine loss it replaces.

    Covariance is measured as the mean squared *correlation* off the diagonal,
    minus its finite-sample floor ``1/(n-1)`` (n = 2 x batch). The usual VICReg
    formula (sum of squared off-diagonal covariances divided by the projection
    dimension) is inflated by roughly ``d/(n-1)`` at small batch: at 20 samples
    and 128 dims even independent noise scores ~6.7, which made the term 20x
    larger than invariance before any collapse existed. Subtracting the floor
    leaves only excess correlation, so the term is zero for a genuinely
    decorrelated representation and grows when dimensions collapse. The raw
    value is kept in ``last_terms["cov_raw"]`` for comparison.

    ``last_terms`` exposes the detached sub-losses for per-epoch logging.
    """

    def __init__(self, proj_dim=128, var_weight=1.0, cov_weight=1.0,
                 eps=1e-4, seed=0):
        super().__init__()
        self.proj_dim = int(proj_dim)
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.eps = float(eps)
        self.seed = int(seed)
        #: in_dim -> frozen projection, float32, CPU. Plain tensors on purpose:
        #: they must not appear in model.parameters() or receive gradients.
        self._projections = {}
        self.last_terms = {}

    def _projection(self, in_dim, device):
        weight = self._projections.get(in_dim)
        if weight is None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.seed * 100_003 + in_dim)
            weight = torch.randn(in_dim, self.proj_dim, generator=generator)
            weight = weight / math.sqrt(in_dim)
            self._projections[in_dim] = weight
        if weight.device != device:
            weight = weight.to(device)
            self._projections[in_dim] = weight
        return weight

    def forward(self, feat_v1, feat_v2):
        # AMP gives fp16 features; the statistics below are unstable there.
        h1 = feat_v1.float() @ self._projection(feat_v1.shape[1], feat_v1.device)
        h2 = feat_v2.float() @ self._projection(feat_v2.shape[1], feat_v2.device)

        scale = math.sqrt(self.proj_dim)
        a = F.normalize(h1, dim=1) * scale
        b = F.normalize(h2, dim=1) * scale
        inv = F.mse_loss(a, b)

        both = torch.cat([h1, h2], dim=0)
        centred = both - both.mean(dim=0, keepdim=True)
        std = centred.std(dim=0, unbiased=False)
        # Detached global scale keeps var/cov comparable across levels.
        z = centred / (std.mean().detach() + self.eps)

        var = F.relu(1.0 - z.std(dim=0, unbiased=False)).mean()
        # Correlation is computed on the centred projection itself, not on the
        # globally rescaled z, so the per-dimension normalisation is consistent.
        cov = centred.T @ centred / max(1, centred.shape[0] - 1)
        denom = torch.outer(std, std) + self.eps
        corr = cov / denom
        off_diagonal = corr - torch.diag_embed(torch.diagonal(corr))
        dim = self.proj_dim
        mean_sq_corr = (off_diagonal**2).sum() / (dim * (dim - 1))
        floor = 1.0 / max(1, z.shape[0] - 1)
        cov_term = torch.clamp(mean_sq_corr - floor, min=0.0)

        self.last_terms = {
            "inv": inv.detach(),
            "var": var.detach(),
            "cov": cov_term.detach(),
            "cov_raw": mean_sq_corr.detach(),
        }
        return inv + self.var_weight * var + self.cov_weight * cov_term
