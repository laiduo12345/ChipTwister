"""Public simulator observations and the shared 51-feature equity encoder."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pokermodel.constants import EVENT_TYPES, STREETS
from pokermodel.fullhouse.encoding import encode
from pokermodel.fullhouse.upstream.features import load_preflop_equity
from pokermodel.rules import CARD_INDEX as CARD
from pokermodel.rules import DECK

from .game import menu, rank


@dataclass(slots=True)
class Observation:
    cards: tuple
    players: np.ndarray
    priors: np.ndarray
    history: tuple
    hero: int
    street: int
    pot: int
    bet: int
    minimum: int
    bb: int
    strength: int
    targets: tuple


@dataclass(slots=True)
class SeatedObservation(Observation):
    player_ids: tuple


def observe(h):
    hero = h.players[h.actor]
    ps = np.asarray(
        [
            (p.initial, p.stack, p.street, p.total, p.folded, p.acted, p.faced)
            for p in h.players.values()
        ],
        dtype=np.int32,
    )
    values = (
        tuple(CARD[c] for c in (*hero.hole, *h.board)),
        ps,
        h.priors,
        h.packed_history,
        h.actor,
        h.street,
        int(ps[:, 3].sum()),
        h.current_bet,
        h.min_raise,
        h.bb,
        rank(tuple(hero.hole), tuple(h.board)),
        tuple(menu(h)),
    )
    ids = getattr(h, "player_ids", None)
    return Observation(*values) if ids is None else SeatedObservation(*values, ids)


@lru_cache(maxsize=1)
def equity_table():
    return load_preflop_equity(Path("artifacts/fullhouse/preflop_equity.npz"))


def public_features(o):
    # DealBank seats are contiguous in button-relative order. The same frozen encoder
    # serves public requests. This adapter avoids building and validating a full API request.
    players = [
        SimpleNamespace(
            stack=int(p[1]),
            streetContribution=int(p[2]),
            totalContribution=int(p[3]),
            folded=bool(p[4]),
        )
        for p in o.players
    ]
    actions = [
        SimpleNamespace(playerIndex=seat, actionType=EVENT_TYPES[k], targetContribution=target)
        for k, street, seat, target, _, _ in o.history[-500:]
        if street == o.street and k < 5
    ]
    state = SimpleNamespace(
        street=STREETS[o.street],
        bigBlind=o.bb,
        pot=o.pot,
        currentBet=o.bet,
        minFullRaiseIncrement=o.minimum,
        heroIndex=o.hero,
        holeCards=[DECK[i] for i in o.cards[:2]],
        communityCards=[DECK[i] for i in o.cards[2:]],
        players=players,
        actions=actions,
    )
    return encode(state, equity_table(), (np.asarray(o.targets) >= 0).astype(np.float32))
