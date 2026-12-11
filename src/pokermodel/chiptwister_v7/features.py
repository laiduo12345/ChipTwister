"""Public actor observations and separate privileged four-seat training inputs."""

from copy import copy

import numpy as np

from pokermodel.shared.feature_tensors import batch as batch
from pokermodel.shared.postflop import (
    FILM_WIDTH as FILM_WIDTH,
)
from pokermodel.shared.postflop import (
    MAX_SEATS as MAX_SEATS,
)
from pokermodel.shared.postflop import (
    PUBLIC_WIDTH as PUBLIC_WIDTH,
)
from pokermodel.shared.postflop import (
    SEAT_WIDTH as SEAT_WIDTH,
)
from pokermodel.shared.postflop import (
    compact_private_features,
    public_postflop_features,
)

from .actions import V7_MENU
from .combinations import _shared_rows, combo_cards, unblocked


def _action_features(hand, menu):
    targets = np.asarray(menu.targets(hand))
    hero = hand.players[hand.actor]
    pot = sum(p.total for p in hand.players.values())
    owed = max(0, hand.current_bet - hero.street)
    adds = np.maximum(0, targets - hero.street)
    actions = np.column_stack(
        (
            np.arange(menu.size) / (menu.size - 1),
            np.full(menu.size, owed / pot),
            np.log1p(adds / pot),
            adds == hero.stack,
            np.full(menu.size, owed / (pot + owed)),
        )
    )
    return {"actions": actions.astype(np.float32), "mask": targets >= 0}


def legal_features(hand, menu=V7_MENU):
    return public_postflop_features(hand) | _action_features(hand, menu)


def private_features(hand, rng, samples=16, menu=V7_MENU):
    x = compact_private_features(hand, rng, samples)
    for field in ("anchors", "anchored"):
        x[field] = np.pad(x[field][:2], (0, menu.size - 2))
    return x


def legal_features_for_combos(hand, combos, *, menu=V7_MENU, reuse_public=True):
    combos = np.asarray(combos)
    if combos.ndim != 1:
        raise ValueError("Expected a vector of combo indices")
    if not len(combos):
        return []
    if combos.dtype.kind not in "iu" or combos.min() < 0 or combos.max() >= 1326:
        raise ValueError("Invalid combo index")
    if not unblocked(hand.board)[combos].all():
        raise ValueError("Combo overlaps the visible board")
    view = copy(hand)
    hero = copy(hand.players[hand.actor])
    view.players = hand.players | {hand.actor: hero}
    view.public_street_cache = {}
    if reuse_public:
        actions = _action_features(view, menu)
        return [row | actions for row in _shared_rows(view, hero, combos)]
    rows = []
    for combo in combos:
        hero.hole = combo_cards(combo)
        rows.append(legal_features(view, menu))
    return rows
