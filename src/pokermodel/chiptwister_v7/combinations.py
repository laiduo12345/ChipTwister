"""Public reconstruction and shared tensors for counterfactual hero combinations."""

import numpy as np

from pokermodel.fullhouse.upstream.features import _evaluate_hand_strength, detect_draws
from pokermodel.rules import CARD_INDEX, DECK
from pokermodel.shared.feature_tensors import card_grid
from pokermodel.shared.game import COMBOS, CheckedHand
from pokermodel.shared.observations import equity_table
from pokermodel.shared.postflop import public_postflop_features
from pokermodel.shared.preflop_context import range_features
from pokermodel.shared.utility import relative_order

LEFT, RIGHT = COMBOS.T


def combo_cards(combo):
    return [DECK[i] for i in COMBOS[combo]]


def public_key(hand):
    return (
        tuple(sorted(hand.starting.items())),
        hand.button,
        hand.sb,
        hand.bb,
        hand.packed_history,
        tuple(hand.board),
    )


def unblocked(cards):
    available = np.ones(52, dtype=bool)
    available[[CARD_INDEX[c] for c in cards]] = False
    return available[LEFT] & available[RIGHT]


def _deck(hand, assigned, rng):
    """Build a full deck using only exposed board cards and explicitly assigned holes."""
    order = hand.clockwise(hand.button)
    n = len(order)
    slots = [None] * 52
    for i, seat in enumerate(order):
        if seat in assigned:
            slots[i], slots[i + n] = assigned[seat]
    board_slots = (2 * n + 1, 2 * n + 2, 2 * n + 3, 2 * n + 5, 2 * n + 7)
    for i, card in zip(board_slots, hand.board, strict=False):
        slots[i] = card
    used = [card for card in slots if card is not None]
    if len(used) != len(set(used)):
        raise ValueError("Specified holes are blocked")
    remaining = [card for card in DECK if card not in used]
    if rng is not None:
        rng.shuffle(remaining)
    fill = iter(remaining)
    return [next(fill) if card is None else card for card in slots]


def public_replay(hand):
    stacks, button, sb, bb, *_ = public_key(hand)
    return CheckedHand(dict(stacks), button, 0, sb, bb, deck=_deck(hand, {}, None))


def _upstream_card(card):
    return "cdhs".index(card[1]) * 13 + "23456789TJQKA".index(card[0])


def _shared_rows(view, hero, combos):
    hero.hole = combo_cards(combos[0])
    template = public_postflop_features(view)
    live = [s for s in relative_order(view) if not view.players[s].folded]
    board = [_upstream_card(card) for card in view.board]
    board_ids = [CARD_INDEX[card] for card in view.board]
    paired, suited, offsuit = equity_table()
    for combo in combos:
        hero.hole = combo_cards(combo)
        c0, c1 = (_upstream_card(card) for card in hero.hole)
        r0, r1, s0, s1 = c0 % 13, c1 % 13, c0 // 13, c1 // 13
        hi, lo = max(r0, r1), min(r0, r1)
        equity = paired[r0] if r0 == r1 else (suited if s0 == s1 else offsuit)[hi, lo]
        fd, oesd, gut, outs, nfd = detect_draws([c0, c1], board, view.street)
        public = template["public"].copy()
        public[:12] = [
            equity,
            _evaluate_hand_strength(c0, c1, board),
            fd,
            oesd,
            gut,
            outs / 20,
            nfd,
            hi / 12,
            lo / 12,
            s0 == s1,
            r0 == r1,
            (hi - lo - 1) / 12 if hi != lo else 0,
        ]
        public[14] = sum(c % 13 > hi for c in board) / 5
        ranges, public[51:65] = range_features(view, live)
        seats = template["seats"].copy()
        seats[:, 13:] = ranges
        cards = card_grid([*COMBOS[combo], *board_ids])
        yield template | {"public": public, "seats": seats, "cards": cards}
