from losses.ce import WeightedCELoss
from losses.composite import LossComposite
from losses.consistency import ConsistencyCosLoss, ConsistencyL1Loss, ConsistencyL2Loss
from losses.similarity import SimilarityMSELoss

__all__ = [
    "WeightedCELoss",
    "SimilarityMSELoss",
    "ConsistencyCosLoss",
    "ConsistencyL1Loss",
    "ConsistencyL2Loss",
    "LossComposite",
]
