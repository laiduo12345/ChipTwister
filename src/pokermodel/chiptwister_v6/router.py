"""Frozen preflop chart and postflop dispatch for the complete 2–9 seat game."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from pokermodel.fullhouse.fallback import Frozen
from pokermodel.rules import CARD_INDEX
from pokermodel.shared.game import action_kind, hand_class, menu
from pokermodel.shared.preflop_context import chart_actions, preflop_line, public_action

from . import SCHEMA
from .features import batch, legal_features
from .nets import GTOPolicyNetV6, from_weights


def draw(h, index, probs):
    # All arms use the same uniform for a given seat's k-th decision on that street.
    k = sum(
        s == h.street and seat == h.actor and kind < 5 for kind, s, seat, *_ in h.packed_history
    )
    payload = f"chip-eval-v1/{index}/{h.actor}/{h.street}/{k}".encode()
    u = (int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") >> 11) / 2**53
    p = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Invalid evaluation policy")
    return int(np.searchsorted(np.cumsum(p), u * p.sum(), side="right").clip(0, 4))


class V6Router:
    def __init__(self, actor, device="cpu", fallback=None):
        self.actor, self.device = actor, device
        self.fallback = fallback

    @classmethod
    def load(cls, path, device="cpu", fallback=None):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] != SCHEMA:
            raise ValueError("Unexpected policy checkpoint schema")
        return cls(from_weights(GTOPolicyNetV6, data["actor"], device), device, fallback)

    @staticmethod
    def flop_live(hand):
        folded_preflop = {seat for seat, kind, _ in preflop_line(hand) if kind == "FOLD"}
        return len(hand.players) - len(folded_preflop)

    @staticmethod
    def route(hand):
        if hand.terminal:
            raise ValueError("Cannot route a terminal hand")
        if hand.street == 0:
            return "preflop"
        if V6Router.flop_live(hand) >= 5:
            return "Fullhouse"
        return SCHEMA

    def distribution(self, hand):
        """Return concrete legal action/target pairs and their probabilities."""
        route = self.route(hand)
        if route == "preflop":
            public = [public_action(*move, hand.bb) for move in preflop_line(hand)]
            actions = chart_actions(hand, public)
            own = hand_class(*(CARD_INDEX[c] for c in hand.players[hand.actor].hole))
            probs = np.array([row[own] for row in actions.values()], dtype=np.float64)
            return tuple(actions), probs / probs.sum()
        probs = self.policy(hand)
        moves = menu(hand)
        return tuple((action_kind(hand, i), m) for i, m in enumerate(moves) if m >= 0), probs[
            np.asarray(moves) >= 0
        ]

    @torch.inference_mode()
    def policies(self, hands):
        result = np.empty((len(hands), 5), dtype=np.float32)
        active = []
        for i, hand in enumerate(hands):
            route = self.route(hand)
            if route == "preflop":
                raise ValueError("Use distribution() for concrete frozen preflop sizes")
            if route == "Fullhouse":
                if self.fallback is None:
                    self.fallback = Frozen(Path("artifacts/fullhouse"))
                result[i] = self.fallback.policy(hand)
            else:
                active.append(i)
        if active:
            x = batch([legal_features(hands[i]) for i in active], self.device)
            result[active] = self.actor.probabilities(x).cpu().numpy()
        return result

    def policy(self, hand):
        return self.policies([hand])[0]

    def act(self, hand, index):
        if self.route(hand) == "preflop":
            actions, probs = self.distribution(hand)
            # The common-random-number draw supports a variable number of chart sizes.
            hand.play(*actions[draw(hand, index, probs)])
        else:
            slot = draw(hand, index, self.policy(hand))
            hand.play(action_kind(hand, slot), menu(hand)[slot])
