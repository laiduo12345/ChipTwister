"""Public reconstruction of frozen preflop reach and board-relative range features."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import eval7
import numpy as np

from pokermodel.constants import EVENT_TYPES
from pokermodel.rules import CARD_INDEX, DECK

from .chart import Roots, normalize, positions
from .game import CLASSES, COMBOS, EVAL, TreeHand, bounds

TABLE = Path("data/chiptwister/preflop.npz")
EPSILON = 0.05
N_COMBOS = len(COMBOS)
LEFT, RIGHT = COMBOS.T
ACTION_IDS = frozenset(EVENT_TYPES.index(kind) for kind in ("FOLD", "CHECK", "CALL", "RAISE"))
EVAL_PAIRS = tuple((EVAL[DECK[a]], EVAL[DECK[b]]) for a, b in COMBOS)
RANK_BITS = 1 << (np.arange(52) // 4)
SUITS = np.arange(52) % 4
COMBO_RANK_BITS = RANK_BITS[LEFT] | RANK_BITS[RIGHT]
COMBO_SUITS = np.eye(4, dtype=np.int8)[SUITS[LEFT]] + np.eye(4, dtype=np.int8)[SUITS[RIGHT]]
COMBO_RANK_PAIR = (LEFT // 4) * 13 + RIGHT // 4
STRAIGHTS = [sum(1 << rank for rank in range(start, start + 5)) for start in range(9)]
STRAIGHTS.append((1 << 12) | 15)
STRAIGHT_COMPLETIONS = np.zeros(8192, dtype=np.uint8)
for _ranks in range(8192):
    _outs = {missing for pattern in STRAIGHTS if (missing := pattern & ~_ranks).bit_count() == 1}
    STRAIGHT_COMPLETIONS[_ranks] = len(_outs)


@lru_cache(maxsize=1)
def tables():
    return Roots(TABLE)


def chart_actions(hand, public, loose=0.0):
    """Project chart actions into the simulator's legal preflop menu."""
    n = len(hand.players)
    family = "headsup" if n == 2 else "spin" if n == 3 else "sixmax"
    labels = dict(zip([hand.button, *hand.clockwise(hand.button)[:-1]], positions(n), strict=True))
    p = hand.players[hand.actor]
    history = tuple((labels[s], k, v) for s, k, v in normalize(public, family))
    effective = min(
        p.initial,
        max(q.initial for q in hand.players.values() if not q.folded and q.seat != p.seat),
    )
    chart = tables()
    node = chart.match(family, effective / hand.bb, labels[p.seat], history)
    owed, top, can_raise = bounds(hand)
    passive = ("CALL", min(top, hand.current_bet)) if owed else ("CHECK", p.street)
    fallback = ("FOLD", p.street) if owed else passive
    actions = {}
    for i, entry in enumerate(chart.nodes[node]["actions"]):
        kind = entry["kind"]
        if kind == "fold" and owed:
            move = fallback
        elif (kind == "call" and owed) or (kind == "check" and not owed):
            move = passive
        elif kind in ("raise", "all-in") and can_raise:
            minimum = hand.current_bet + hand.min_raise
            if kind == "raise" and top < minimum:
                continue
            target = (
                top
                if kind == "all-in"
                else min(top, max(minimum, (entry["sizeBbHundredths"] * hand.bb + 50) // 100))
            )
            move = ("RAISE", target)
        elif kind == "all-in" and owed and top <= hand.current_bet:
            move = passive
        else:
            continue
        actions[move] = actions.get(move, 0) + chart.freq[node, i]
    actions.setdefault(fallback, np.zeros(169, dtype=np.float32))
    total = sum(actions.values())
    actions[fallback] = actions[fallback] + (total == 0)
    probs = {a: (1 - loose) * v / np.maximum(total, 1) for a, v in actions.items()}
    if loose:
        probs[passive] = probs.get(passive, 0) + np.full(169, loose, dtype=np.float32)
    return probs


def public_action(seat, kind, target, bb):
    return seat, kind.lower(), target * 100 // bb if kind == "RAISE" else 0


def preflop_line(hand):
    return tuple(
        (seat, EVENT_TYPES[kind], target)
        for kind, street, seat, target, *_ in hand.packed_history
        if street == 0 and kind in ACTION_IDS
    )


@dataclass(frozen=True)
class PreflopPriorContext:
    classes: np.ndarray
    combos: np.ndarray
    smoothed: np.ndarray
    width: np.ndarray
    last_aggressor: int | None
    entry: np.ndarray
    raises: int

    @classmethod
    def for_hand(cls, hand):
        context = getattr(hand, "preflop_context", None)
        if context is None:
            if hand.street == 0:
                raise ValueError("The preflop prior requires a completed preflop line")
            context = reconstruct(
                tuple(hand.starting.items()), hand.button, hand.sb, hand.bb, preflop_line(hand)
            )
            hand.preflop_context = context
            hand.public_street_cache = {}
        return context


@lru_cache(maxsize=4096)
def reconstruct(stacks, button, sb, bb, line):
    # A fixed placeholder deck runs the public rules. Chart weights never read its cards.
    replay = TreeHand(dict(stacks), button, 0, sb=sb, bb=bb)
    weights = np.ones((9, 169), np.float32)
    entry = np.zeros(9, np.float32)
    public = []
    raises, last = 0, None
    for seat, kind, target in line:
        if replay.street != 0 or replay.actor != seat:
            raise ValueError("Preflop history is inconsistent with public betting order")
        probs = chart_actions(replay, public)
        if kind == "RAISE":
            raises += 1
            last = seat
            entry[seat] = (2 + min(raises, 3)) / 5
        elif kind == "CALL" and entry[seat] < 3 / 5:
            entry[seat] = 2 / 5 if raises else 1 / 5
        likelihood = probs.get((kind, target))
        if likelihood is None and kind == "RAISE":
            candidates = [move for move in probs if move[0] == kind]
            if candidates:
                likelihood = probs[
                    min(candidates, key=lambda move: (abs(move[1] - target), move[1]))
                ]
        if likelihood is not None:
            updated = weights[seat] * likelihood
            mass = updated.max()
            if mass > 0:
                weights[seat] = updated / mass
        public.append(public_action(seat, kind, target, bb))
        replay.play(kind, target)
    combos = weights[:, CLASSES].copy()
    width = combos.mean(axis=1)
    smoothed = (1 - EPSILON) * combos / combos.sum(axis=1, keepdims=True) + EPSILON / N_COMBOS
    for values in (weights, combos, smoothed, width, entry):
        values.flags.writeable = False
    return PreflopPriorContext(weights, combos, smoothed, width, last, entry, raises)


@lru_cache(maxsize=4096)
def board_data(board):
    """Evaluate all board-compatible combinations once, across every hero and seat."""
    ids = np.array([CARD_INDEX[c] for c in board])
    allowed = np.ones(52, dtype=bool)
    allowed[ids] = False
    indices = np.flatnonzero(allowed[LEFT] & allowed[RIGHT])
    shared = [EVAL[c] for c in board]
    counts = np.bincount(SUITS[ids], minlength=4)
    suit = int(counts.argmax())
    # Ranks and membership of the sole possible flush suit fully determine
    # eval7's result. Reuse each score across equivalent physical combos.
    grouping = COMBO_RANK_PAIR[indices]
    if counts[suit] >= 3:
        grouping = 4 * grouping + 2 * (SUITS[LEFT[indices]] == suit)
        grouping += SUITS[RIGHT[indices]] == suit
    _, first, inverse = np.unique(grouping, return_index=True, return_inverse=True)
    evaluate = eval7.evaluate
    pairs = EVAL_PAIRS
    representative = [evaluate([*shared, *pairs[i]]) for i in indices[first]]
    ranks = np.asarray(representative, dtype=np.int32)[inverse]
    category = ranks >> 24
    top_pair = (category == 1) & (((ranks >> 16) & 15) >= (ids // 4).max())
    draw = (category == 4) | (category == 5) | (category == 8)
    if len(board) < 5:
        eligible = np.flatnonzero((counts >= 2) & (counts <= 3))
        flush_draw = np.zeros(len(indices), dtype=bool)
        for suit in eligible:
            flush_draw |= COMBO_SUITS[indices, suit] == 4 - counts[suit]
        board_bits = np.bitwise_or.reduce(RANK_BITS[ids])
        all_bits = board_bits | COMBO_RANK_BITS[indices]
        straight_draw = (STRAIGHT_COMPLETIONS[all_bits] >= 2) & (all_bits != board_bits)
        draw |= (flush_draw | straight_draw) & (category < 4)
    structure = np.stack(
        (category == 0, category == 1, top_pair | (category >= 2), category >= 2, draw), axis=1
    ).astype(np.float32)
    order = np.argsort(ranks, kind="stable")
    indices, ranks = indices[order], ranks[order]
    groups = np.r_[0, np.flatnonzero(ranks[1:] != ranks[:-1]) + 1]
    return indices, ranks, structure[order], LEFT[indices], RIGHT[indices], groups


def upper_tail(mass, fraction):
    """Assign fractional weight at the cutoff to keep tied ranks exchangeable."""
    ahead = mass[::-1].cumsum()[::-1] - mass
    return np.clip(fraction - ahead, 0, mass)


def range_features(hand, seats):
    """Cache by board and hero, then select the active seats at this decision."""
    context = PreflopPriorContext.for_hand(hand)
    hero = hand.actor
    board = tuple(sorted(hand.board[:3])) + tuple(hand.board[3:])
    hole = tuple(sorted(hand.players[hero].hole))
    key = (board, hero, hole)
    cache = hand.public_street_cache
    if key not in cache:
        indices, ranks, structure, a, b, groups = board_data(board)
        c, d = (CARD_INDEX[card] for card in hole)
        keep = (a != c) & (b != c) & (a != d) & (b != d)
        weights = np.ascontiguousarray(context.smoothed[:, indices])
        weights[hero] = context.combos[hero, indices]
        weights *= keep
        mass = weights.sum(axis=1, keepdims=True)
        available = keep.sum()
        if not mass[hero, 0]:
            weights[hero] = keep
            mass[hero, 0] = available
        weights /= mass
        summaries = weights @ structure
        hero_rank = eval7.evaluate([EVAL[c] for c in (*board, *hole)])
        left, right = (
            ranks.searchsorted(hero_rank, side="left"),
            ranks.searchsorted(hero_rank, side="right"),
        )
        win = weights[:, :left].sum(axis=1)
        tie = weights[:, left:right].sum(axis=1)
        weights_by_rank = np.add.reduceat(weights, groups, axis=1)
        hero_cdf = weights_by_rank[hero].cumsum() - weights_by_rank[hero] / 2
        range_adv = 0.5 - weights_by_rank @ hero_cdf
        uniform_rank = np.add.reduceat(keep.astype(np.float32), groups) / available
        nuts = weights_by_rank @ (upper_tail(uniform_rank, 0.10) / uniform_rank.clip(1e-12))
        nut_adv = nuts[hero] - nuts
        tail = upper_tail(uniform_rank, 0.15) / uniform_rank.clip(1e-12)
        domination = weights_by_rank @ (tail * (ranks[groups] > hero_rank))
        if len(cache) >= 32:
            cache.pop(next(iter(cache)))
        cache[key] = summaries, win, tie, domination, range_adv, nut_adv
    summaries, win, tie, domination, range_adv, nut_adv = cache[key]
    seats = list(seats)
    others = seats[1:]
    features = np.zeros((4, 8), np.float32)
    features[: len(seats), 0] = context.width[seats]
    features[: len(seats), 1] = [s == context.last_aggressor for s in seats]
    features[: len(seats), 2] = context.entry[seats]
    features[: len(seats), 3:] = summaries[seats]
    pair = np.zeros((3, 3), np.float32)
    pair[: len(others)] = np.stack((win[others], tie[others], domination[others]), axis=1)
    equity = win[others] + 0.5 * tie[others]
    public = np.r_[
        pair.ravel(),
        equity.min(),
        equity.prod(),
        win[hero] + tie[hero],
        range_adv[others].mean(),
        nut_adv[others].mean(),
    ].astype(np.float32)
    return features, public
