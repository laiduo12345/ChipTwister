"""Hero-relative public observations and compact privileged critic inputs."""

from copy import copy

import numpy as np

from pokermodel.rules import CARD_INDEX

from .feature_tensors import public_feature_tensors
from .game import action_kind, menu, rank
from .preflop_context import PreflopPriorContext, range_features
from .utility import awards, live_order, pot_scale, rank_samples, relative_order, stack_delta

MAX_SEATS = 4
SEAT_WIDTH = 21
PUBLIC_WIDTH = 73
FILM_WIDTH = 11


def _button_zero(hand):
    # The shared Fullhouse adapter indexes players in button-relative order.
    order = [hand.button, *hand.clockwise(hand.button)[:-1]]
    if list(hand.players) == order == list(range(len(order))):
        return hand
    index = {seat: i for i, seat in enumerate(order)}
    h = copy(hand)
    h.order = list(range(len(order)))
    h.players = {i: copy(hand.players[s]) for i, s in enumerate(order)}
    for i, p in h.players.items():
        p.seat = i
    h.actor, h.button = index[hand.actor], 0
    h.packed_history = tuple((k, st, index.get(s, 9), *v) for k, st, s, *v in hand.packed_history)
    return h


def _hero_relative_public_features(hand):
    h = _button_zero(hand)
    x = public_feature_tensors(h)
    n, hero = len(h.players), h.actor
    old = x["seats"][:n]
    live = [not p.folded for p in h.players.values()]
    active = [ok and p.stack > 0 for ok, p in zip(live, h.players.values(), strict=True)]
    order = relative_order(hand)
    aggressor = {}
    for kind, street, seat, *_ in hand.packed_history:
        if kind in (3, 4):
            aggressor[street] = seat
    seats = np.zeros((9, 13), np.float32)
    seats[:n, :8] = np.roll(old, -hero, axis=0)
    after = hand.pending - {hand.actor}
    for j, s in enumerate(order):
        p = hand.players[s]
        seats[j, 8:] = [
            not p.folded,
            not p.folded and p.stack > 0,
            s in after,
            s == aggressor.get(hand.street),
            s == aggressor.get(0),
        ]
    first_order = [
        s
        for s in hand.clockwise(hand.button)
        if not hand.players[s].folded and hand.players[s].stack
    ]
    role = first_order.index(hand.actor)
    pot_bb = sum(p.total for p in hand.players.values()) / hand.bb
    effective = min(
        hand.players[hand.actor].stack,
        max((hand.players[s].stack for s in first_order if s != hand.actor), default=0),
    )
    x["public"][45] = sum(live) / 9
    x["seats"] = seats
    x["structure"] = np.r_[
        x["structure"],
        np.asarray(
            [
                sum(active) / 9,
                any(a and not b for a, b in zip(live, active, strict=True)),
                np.log1p(effective / hand.bb / pot_bb),
                role == 0,
                0 < role < len(first_order) - 1,
                role == len(first_order) - 1,
            ],
            np.float32,
        ),
    ]
    return x


def _hero_relative_private_features(h, rng, samples=32, *, exact_hu=False):
    order = relative_order(h)
    live = live_order(h)
    ranks = rank_samples(h, live, rng, None if exact_hu and len(live) == 2 else samples)
    pot = sum(p.total for p in h.players.values())
    shares = awards(h, live, ranks) / pot
    # Suit signatures prioritize board streets then distinguish private hands.
    # Sort the unordered collection of remaining hole signatures as a tie-break.
    board = [CARD_INDEX[c] for c in h.board]
    holes = {s: [CARD_INDEX[c] for c in h.players[s].hole] for s in live}

    def signature(suit, cards):
        return sum(1 << (c // 4) for c in cards if c % 4 == suit)

    def suit_key(suit):
        return (
            signature(suit, board[:3]),
            signature(suit, board[3:4]),
            signature(suit, board[4:]),
            signature(suit, holes[h.actor]),
            tuple(sorted((signature(suit, hand) for hand in holes.values()), reverse=True)),
            tuple(signature(suit, holes[s]) for s in order if s in holes),
        )

    suit_map = np.argsort(sorted(range(4), key=suit_key, reverse=True))
    unit = pot_scale(h)
    delta = stack_delta(h)
    token = np.zeros((9, 64), np.float32)
    mask = np.zeros(9, bool)
    for j, seat in enumerate(order):
        if seat not in holes:
            continue
        i = live.index(seat)
        mask[j] = True
        for c in holes[seat]:
            token[j, suit_map[c % 4] * 13 + c // 4] = 1
        ids = holes[seat] + board
        flush = np.bincount(np.array(ids) % 4, minlength=4).max()
        rr = set(c // 4 for c in ids)
        if 12 in rr:
            rr.add(-1)
        run = max(sum(r in rr for r in range(start, start + 5)) for start in range(-1, 9))
        p = h.players[seat]
        percentile = (ranks < ranks[:, i : i + 1]).sum(1).mean() / max(1, len(live) - 1)
        token[j, 52:] = [
            shares[i],
            percentile,
            (rank(tuple(p.hole), tuple(h.board)) >> 24) / 8,
            flush / 7,
            flush == 4,
            run / 5,
            run == 4,
            delta[seat] / unit,
            p.stack / h.bb / unit,
            pot / h.bb / unit,
            p.street / h.bb / unit,
            p.total / h.bb / unit,
        ]
    child = h.fork()
    child.play(action_kind(h, 1), menu(h)[1])
    anchored = np.array([True, child.terminal, False, False, False])
    anchors = np.zeros(5, np.float32)
    anchors[0] = delta[h.actor] / unit
    if child.terminal:
        # Same runouts as the input, different pot layers after call/refund.
        ev = awards(child, live, ranks)[live.index(h.actor)]
        p = child.players[h.actor]
        anchors[1] = (p.initial - p.total + ev - h.root_stack[h.actor]) / h.bb / unit
    fixed = sum(delta[s] for s in h.order if h.players[s].folded)
    return dict(
        private=token,
        live_mask=mask,
        unit=np.float32(unit),
        live_total=np.float32((h.root_pot / h.bb - fixed) / unit),
        anchored=anchored,
        anchors=anchors,
    )


def public_postflop_features(hand):
    order = relative_order(hand)
    indices = [i for i, seat in enumerate(order) if not hand.players[seat].folded]
    k = len(indices)
    if hand.street == 0 or hand.terminal or not 2 <= k <= MAX_SEATS:
        raise ValueError("Expected an actionable 2–4 player postflop node")
    view = copy(hand)
    # The public encoder discards simulator priors before constructing the observation.
    view.priors = None
    x = _hero_relative_public_features(view)
    live = [order[i] for i in indices]
    ranges, public = range_features(hand, live)
    seats = np.zeros((MAX_SEATS, SEAT_WIDTH), dtype=np.float32)
    seats[:k, :13] = x["seats"][indices]
    seats[:, 13:] = ranges
    pot = np.eye(4, dtype=np.float32)[min(3, PreflopPriorContext.for_hand(hand).raises)]
    # The opening bet makes a player face a bet at raise depth zero.
    raises = sum(kind == 4 and street == hand.street for kind, street, *_ in hand.packed_history)
    x["film"] = np.r_[
        np.eye(3, dtype=np.float32)[k - 2],
        np.eye(3, dtype=np.float32)[min(2, raises)],
        np.log1p(x["actions"][1, 1]),
        pot,
    ].astype(np.float32)
    x["public"] = np.concatenate((x["public"], public, pot, x["structure"][-4:]))
    x["seats"] = seats
    x["seat_mask"] = np.arange(MAX_SEATS) < k
    return x


def compact_private_features(hand, rng, samples=32, *, exact_hu=False):
    x = _hero_relative_private_features(hand, rng, samples, exact_hu=exact_hu)
    live = x["private"][x["live_mask"]]
    if not 2 <= len(live) <= MAX_SEATS:
        raise ValueError("Expected 2–4 live players for the critic")
    tokens = np.zeros((MAX_SEATS, live.shape[-1]), dtype=live.dtype)
    tokens[: len(live)] = live
    return x | {"private": tokens, "live_mask": np.arange(MAX_SEATS) < len(live)}
