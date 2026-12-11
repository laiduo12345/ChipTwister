"""Flop-relative chip accounting in physical seat order.

The live value head excludes already-folded seats. A later fold fixes its
owner's net loss, so that loss must be removed from the remaining live sum.
"""

from itertools import combinations

import eval7
import numpy as np

from pokermodel.rules import DECK

from .game import EVAL


def mark_root(hand):
    if hand.terminal or hand.street != 1 or any(p.street for p in hand.players.values()):
        raise ValueError("Expected an actionable flop start")
    hand.root_stack = np.zeros(9, np.int64)
    for s, p in hand.players.items():
        hand.root_stack[s] = p.stack
    hand.root_pot = sum(p.total for p in hand.players.values())
    hand.root_active = tuple(s for s in hand.order if not hand.players[s].folded)
    return hand


def relative_order(hand):
    hero = hand.order.index(hand.actor)
    return hand.order[hero:] + hand.order[:hero]


def stack_delta(hand):
    out = np.zeros(9)
    for s, p in hand.players.items():
        out[s] = (p.stack - hand.root_stack[s]) / hand.bb
    return out


def pot_scale(hand):
    p = hand.players[hand.actor]
    opp = max(q.stack for q in hand.players.values() if not q.folded and q.seat != p.seat)
    return max(2, sum(q.total for q in hand.players.values()) / hand.bb) + (
        0.15 * min(p.stack, opp) / hand.bb
    )


def rank_samples(before, seats, rng, samples=32):
    """Draw from cards unknown to the simulator observer, never the actual deck suffix."""
    missing = 5 - len(before.board)
    known = set(before.board).union(*(p.hole for p in before.players.values()))
    available = [EVAL[c] for c in DECK if c not in known]
    if samples is None or not missing:
        draws = combinations(available, missing)
    else:
        # Independent uniform ordered k-subsets via partial Fisher-Yates for k <= 2.
        first = rng.integers(len(available), size=samples)
        if missing == 1:
            draws = ((available[a],) for a in first)
        else:
            second = rng.integers(len(available) - 1, size=samples)
            draws = (
                (available[a], available[b + int(b >= a)])
                for a, b in zip(first, second, strict=True)
            )
    base = [[EVAL[c] for c in (*before.players[s].hole, *before.board)] for s in seats]
    return np.array([[eval7.evaluate(cards + list(tail)) for cards in base] for tail in draws])


def awards(hand, seats, ranks):
    """Average payouts in chips. Seats are in odd-chip priority order."""
    gain = np.zeros(len(seats))
    for layer in hand.pots():
        amount = int(layer["amount"])
        eligible = [
            j for j, s in enumerate(seats) if hand.players[s].id in layer["eligiblePlayerIds"]
        ]
        if not eligible:
            raise ValueError("Empty eligible side pot")
        if len(eligible) == 1:
            gain[eligible[0]] += amount
            continue
        rr = ranks[:, eligible]
        winners = rr == rr.max(1, keepdims=True)
        quotient, odd = np.divmod(amount, winners.sum(1, keepdims=True))
        gain[eligible] += (winners * (quotient + (winners.cumsum(1) <= odd))).mean(0)
    return gain


def live_order(hand):
    return [s for s in hand.clockwise(hand.button) if not hand.players[s].folded]


def multiway_locked_utility(before, terminal, rng, samples=32):
    if not terminal.terminal:
        raise ValueError("Locked utility needs a settled transition")
    seats = live_order(terminal)
    if len(seats) == 1 or len(before.board) == 5:
        return stack_delta(terminal)
    ranks = rank_samples(before, seats, rng, samples)
    gain = np.zeros(9)
    for s, p in terminal.players.items():
        # terminal.stack contains the realized award. Reconstruct pre-award
        # balances from post-refund contributions before integrating runouts.
        gain[s] = p.initial - p.total - terminal.root_stack[s]
    gain[seats] += awards(terminal, seats, ranks)
    return gain / terminal.bb
