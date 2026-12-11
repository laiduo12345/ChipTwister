"""Public actor and privileged critic tensors for the V6 action menu."""

from pokermodel.shared.feature_tensors import batch
from pokermodel.shared.postflop import (
    FILM_WIDTH,
    MAX_SEATS,
    PUBLIC_WIDTH,
    SEAT_WIDTH,
)
from pokermodel.shared.postflop import (
    compact_private_features as private_features,
)
from pokermodel.shared.postflop import (
    public_postflop_features as legal_features,
)

__all__ = [
    "FILM_WIDTH",
    "MAX_SEATS",
    "PRIVATE_HAND_CATEGORY",
    "PRIVATE_RANK_PERCENTILE",
    "PUBLIC_WIDTH",
    "SEAT_WIDTH",
    "batch",
    "legal_features",
    "private_features",
]

PRIVATE_RANK_PERCENTILE = 53
PRIVATE_HAND_CATEGORY = 54
