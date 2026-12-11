"""Exact conditional sampler for rare pure-chart clusters of public preflop actions."""

import numpy as np

from .game import CLASSES, COMBOS, TreeHand
from .preflop_context import chart_actions, public_action

CARD_MASKS = (np.uint64(1) << COMBOS[:, 0].astype(np.uint64)) | (
    np.uint64(1) << COMBOS[:, 1].astype(np.uint64)
)


def has_disjoint_holes(weights):
    masks = sorted((CARD_MASKS[row > 0].tolist() for row in weights), key=len)

    def can_assign(i, used):
        if i == len(masks):
            return True
        return any(not (mask & used) and can_assign(i + 1, mask | used) for mask in masks[i])

    return can_assign(0, 0)


def _enumerate(stacks, k):
    hand = TreeHand(dict(enumerate(stacks)), 0, 0, sb=5, bb=10)
    found = []

    def visit(h, public, line, likelihood):
        if h.terminal or sum(not p.folded for p in h.players.values()) < k:
            return
        if h.street == 1:
            if sum(not p.folded for p in h.players.values()) != k:
                return
            weights = [row[CLASSES].astype(np.float64) for row in likelihood]
            if has_disjoint_holes(weights):
                # Ignoring overlap, seat combos are independent uniform draws.
                # Reject across whole proposals to restore physical-deck conditioning.
                mass = float(np.prod([weights.mean() for weights in weights]))
                found.append((line, mass, [row.cumsum().tolist() for row in weights]))
            return
        seat = h.actor
        for move, probs in chart_actions(h, public).items():
            current = likelihood[seat] * probs
            if not current.any():
                continue
            updated = list(likelihood)
            updated[seat] = current
            child = h.fork()
            child.play(*move)
            visit(child, (*public, public_action(seat, *move, h.bb)), (*line, move), updated)

    visit(hand, (), (), [np.ones(169, dtype=np.float64)] * len(stacks))
    return found
