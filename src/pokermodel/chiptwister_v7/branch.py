"""Sampled leaves and two-decision exact river labels for the clean trainer."""

import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from pokermodel.shared.utility import (
    multiway_locked_utility,
    pot_scale,
    relative_order,
    stack_delta,
)

from .actions import draw_action
from .features import batch, legal_features, private_features

EXACT_DEPTH = 2
MAX_RIVER_EXACT_EDGES = 30  # At most five first actions, each with up to five replies.
ETA = 0.20


@dataclass
class Node:
    hand: object
    features: dict
    policy: np.ndarray
    natural: bool = True
    reach: float = 1.0
    cash: np.ndarray | None = None
    penalty: np.ndarray | None = None
    q: np.ndarray | None = None


@dataclass
class Work:
    root: int
    action: int
    hand: object
    stream: int
    weight: float
    depth: int
    cost: np.ndarray = field(default_factory=lambda: np.zeros(9))


@torch.inference_mode()
def probabilities(hands, model, action_menu, device):
    rows = [legal_features(hand, action_menu) for hand in hands]
    return model.probabilities(batch(rows, device)).cpu().numpy()


def _key(hand):
    return hand.seed, hand.actor, tuple(hand.board), hand.packed_history


def _advance(item, action, weight, result, pending, action_menu, mc):
    before = item.hand
    child = before.fork()
    action_menu.play(child, int(action))
    if child.terminal:
        chip_values = multiway_locked_utility(before, child, np.random.default_rng(item.stream), mc)
        result[item.root, item.action, 0] += weight * chip_values
        result[item.root, item.action, 1] += weight * item.cost
    else:
        pending.append(
            Work(item.root, item.action, child, item.stream, weight, item.depth + 1, item.cost)
        )


@torch.inference_mode()
def _distribution_for(hands, actor, anchor, menu, device, cache):
    new = {_key(hand): hand for hand in hands if _key(hand) not in cache}
    keys = tuple(new)
    for start in range(0, len(keys), 192):
        chunk = keys[start : start + 192]
        current = [new[key] for key in chunk]
        x = batch([legal_features(h, menu) for h in current], device)
        p = actor.probabilities(x).cpu().numpy()
        ref = anchor.probabilities(x).cpu().numpy()
        cost = _kl(p, ref)
        cache.update(zip(chunk, zip(p, cost, strict=True), strict=True))


def _kl(p, ref):
    return (p * (np.log(p.clip(1e-12)) - np.log(ref.clip(1e-12)))).sum(axis=-1)


@torch.inference_mode()
def _bootstrap(hands, actor, target, menu, mc, device):
    rows = [
        legal_features(item.hand, menu)
        | private_features(item.hand, np.random.default_rng(item.stream), mc, menu)
        for item in hands
    ]
    x = batch(rows, device)
    p = actor.probabilities(x)
    values, costs, _ = target(x, p, value_only=True)
    return (values * x["unit"][:, None]).cpu().numpy(), (costs * x["unit"][:, None]).cpu().numpy()


def _finish_boundary(items, actor, target, menu, mc, device, result):
    for start in range(0, len(items), 192):
        chunk = items[start : start + 192]
        values, future_costs = _bootstrap(chunk, actor, target, menu, mc, device)
        for item, values_row, costs_row in zip(chunk, values, future_costs, strict=True):
            live = relative_order(item.hand)
            live = [s for s in live if not item.hand.players[s].folded]
            value = stack_delta(item.hand)
            value[live] = values_row[: len(live)]
            result[item.root, item.action, 0] += item.weight * value
            result[item.root, item.action, 1] += item.weight * item.cost
            result[item.root, item.action, 1, live] += item.weight * costs_row[: len(live)]


def branch(nodes, actor, anchor, target, action_menu, seed, *, repeats=8, mc=16, device="cpu"):
    """Enumerate the initial action and its first river response, then sample."""
    result = np.zeros((len(nodes), action_menu.size, 2, 9))
    pending = []
    expanded = defaultdict(set)
    sampled_after_limit = 0
    cache = {}
    for i, node in enumerate(nodes):
        for rep in range(repeats):
            rng = random.Random(f"v7-branch/{seed}/{i}/{rep}")
            stream = rng.getrandbits(62)
            root = node.hand.fork()
            tail = root.deck[root.cursor :].copy()
            rng.shuffle(tail)
            root.deck = root.deck[: root.cursor] + tail
            for action in np.flatnonzero(node.features["mask"]):
                item = Work(i, int(action), root, stream, 1 / repeats, 0)
                _advance(item, action, item.weight, result, pending, action_menu, mc)
                if root.street == 3:
                    expanded[i].add((root.packed_history, int(action)))
    while pending:
        work, pending = pending, []
        boundary = [item for item in work if item.hand.street != nodes[item.root].hand.street]
        follow = [item for item in work if item.hand.street == nodes[item.root].hand.street]
        if boundary:
            _finish_boundary(boundary, actor, target, action_menu, mc, device, result)
        _distribution_for([item.hand for item in follow], actor, anchor, action_menu, device, cache)
        for item in follow:
            hand = item.hand
            p, kl = cache[_key(hand)]
            item.cost = item.cost.copy()
            item.cost[hand.actor] += ETA * pot_scale(hand) * kl
            if hand.street == 3 and item.depth < EXACT_DEPTH:
                for a in np.flatnonzero(p):
                    _advance(item, a, item.weight * p[a], result, pending, action_menu, mc)
                    expanded[item.root].add((hand.packed_history, int(a)))
            else:
                if hand.street == 3:
                    sampled_after_limit += 1
                a = draw_action(hand, item.stream, p)
                _advance(item, a, item.weight, result, pending, action_menu, mc)
    for node, values in zip(nodes, result, strict=True):
        hero = node.hand.actor
        order = [s for s in relative_order(node.hand) if not node.hand.players[s].folded]
        mean = (node.policy[:, None, None] * values).sum(axis=0)
        node.cash = mean[0, order]
        node.penalty = mean[1, order]
        node.q = values[:, 0, hero] - values[:, 1, hero]
    return {
        "exact_depth_limit": EXACT_DEPTH,
        "max_river_exact_edges": max(map(len, expanded.values()), default=0),
        "river_sampled_decisions_beyond_limit": sampled_after_limit,
    }
