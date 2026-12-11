"""Frozen preflop chart, neural postflop router and optional distribution override."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from pokermodel.fullhouse.fallback import Frozen
from pokermodel.rules import CARD_INDEX
from pokermodel.shared.game import action_kind, hand_class, menu
from pokermodel.shared.preflop_context import chart_actions, preflop_line, public_action

from . import SCHEMA
from .actions import V7_MENU, draw_action
from .features import batch, legal_features, legal_features_for_combos
from .nets import GTOPolicyNetV7


class V7Router:
    action_menu = V7_MENU

    def __init__(self, actor, device="cpu", fallback=None):
        self.actor = actor.to(device).eval()
        self.device = device
        self.fallback = fallback

    @classmethod
    def load(cls, path, device="cpu", fallback=None):
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data.get("schema") != SCHEMA or data.get("menu_spec") != V7_MENU.spec():
            raise ValueError("Incompatible V7 checkpoint schema or menu")
        model = GTOPolicyNetV7()
        model.load_state_dict(data["actor"])
        return cls(model, device, fallback)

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
        return "Fullhouse" if V7Router.flop_live(hand) >= 5 else SCHEMA

    def fallback_policy(self, hand):
        if self.fallback is None:
            self.fallback = Frozen(Path("artifacts/fullhouse"))
        return self.fallback.policy(hand)

    @torch.inference_mode()
    def policies(self, hands):
        rows = np.zeros((len(hands), self.action_menu.size), np.float32)
        active = []
        for i, hand in enumerate(hands):
            route = self.route(hand)
            if route == "preflop":
                raise ValueError("Use decide_distribution for chart actions")
            if route == "Fullhouse":
                rows[i, [0, 1, 3, 4, 6]] = self.fallback_policy(hand)
            else:
                active.append(i)
        if active:
            x = batch([legal_features(hands[i], self.action_menu) for i in active], self.device)
            rows[active] = self.actor.probabilities(x).cpu().numpy()
        return rows

    def policy(self, hand):
        return self.policies([hand])[0]

    @torch.inference_mode()
    def combo_policies(self, hand, combos, *, reuse_public=True):
        if self.route(hand) != SCHEMA:
            raise ValueError("Combo inference requires a native V7 node")
        rows = legal_features_for_combos(
            hand, combos, menu=self.action_menu, reuse_public=reuse_public
        )
        if not rows:
            return np.empty((0, self.action_menu.size), dtype=np.float32)
        return self.actor.probabilities(batch(rows, self.device)).cpu().numpy()

    def decide_distribution(self, hand, *, search_hook=None):
        start = perf_counter_ns()
        route = self.route(hand)
        meta = {"source": route}
        if route == "preflop":
            public = [public_action(*move, hand.bb) for move in preflop_line(hand)]
            chart = chart_actions(hand, public)
            own = hand_class(*(CARD_INDEX[c] for c in hand.players[hand.actor].hole))
            actions = tuple(chart)
            probs = np.array([row[own] for row in chart.values()], dtype=np.float64)
            probs /= probs.sum()
        elif route == "Fullhouse":
            targets = menu(hand)
            actions = tuple((action_kind(hand, i), t) for i, t in enumerate(targets) if t >= 0)
            probs = self.fallback_policy(hand)[np.asarray(targets) >= 0]
        else:
            targets = self.action_menu.targets(hand)
            mask = np.asarray(targets) >= 0
            actions = tuple(
                (self.action_menu.action_kind(hand, i), target)
                for i, target in enumerate(targets)
                if target >= 0
            )
            prior = self.policy(hand)
            meta = {"source": "neural"}
            override = search_hook(self, hand, prior.copy()) if search_hook else None
            if override is not None:
                adjusted, info = override
                adjusted = np.asarray(adjusted, dtype=np.float64)
                if (
                    adjusted.shape != mask.shape
                    or not np.isfinite(adjusted).all()
                    or np.any(adjusted < 0)
                    or np.any(adjusted[~mask] != 0)
                    or abs(adjusted.sum() - 1) >= 1e-6
                ):
                    raise ValueError("Invalid search-hook distribution")
                prior, meta = adjusted, {"source": "search", **info}
            probs = prior[mask]
        return actions, probs, meta | {"ms": (perf_counter_ns() - start) / 1e6}

    def act(self, hand, index, *, search_hook=None):
        actions, probs, _ = self.decide_distribution(hand, search_hook=search_hook)
        hand.play(*actions[draw_action(hand, index, probs)])
