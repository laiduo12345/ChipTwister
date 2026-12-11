"""The immutable, street-conditioned 1-B action contract."""

import hashlib
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from pokermodel.shared.game import CheckedHand, action_kind, bounds

NUM_ACTIONS = 7


@dataclass(frozen=True, slots=True)
class ActionMenuV7:
    size = NUM_ACTIONS
    fractions = (Fraction(1, 3), Fraction(1, 2), Fraction(1), Fraction(3, 2))
    slot_names = ("Fold", "Check/Call", "0.33P", "0.5P", "1.0P", "1.5P", "AllIn")

    def targets(self, hand):
        owed, top, aggressive = bounds(hand)
        hero = hand.players[hand.actor]
        targets = [
            hero.street if owed else -1,
            min(top, hand.current_bet) if owed else hero.street,
            -1,
            -1,
            -1,
            -1,
            -1,
        ]
        if not aggressive:
            return targets
        pot = sum(p.total for p in hand.players.values())
        opponent = max(p.stack for s, p in hand.players.items() if s != hand.actor and not p.folded)
        if min(hero.stack, opponent) * 100 < 4 * max(pot * 100, hand.bb):
            targets[6] = top
        seen = set()
        for slot, ratio in enumerate(self.fractions, 2):
            if slot == 2 and (owed or hand.street != 1):
                continue
            if slot == 5 and (owed or hand.street not in (2, 3) or targets[6] >= 0):
                continue
            increment = round(ratio * (pot + owed))
            target = hero.street + owed + increment
            if increment >= max(hand.bb, hand.min_raise) and target < top and target not in seen:
                targets[slot] = target
                seen.add(target)
        return targets

    action_kind = staticmethod(action_kind)

    def play(self, hand, slot):
        if not 0 <= slot < self.size or (target := self.targets(hand)[slot]) < 0:
            raise AssertionError(f"Unavailable V7 action {slot}")
        if isinstance(hand, CheckedHand):
            hand.play(self.action_kind(hand, slot), target)
        else:
            # Validate plain TreeHand clients with the identical checked state transition.
            checked = CheckedHand.__new__(CheckedHand)
            checked.__dict__ = hand.__dict__
            checked.play(self.action_kind(hand, slot), target)

    def nearest_slot(self, hand, kind, target):
        options = [
            (abs(value - target), i)
            for i, value in enumerate(self.targets(hand))
            if value >= 0 and self.action_kind(hand, i) == kind
        ]
        return min(options)[1] if options else None

    def spec(self):
        return dict(
            size=self.size,
            fractions=[str(v) for v in self.fractions],
            slot_names=list(self.slot_names),
            rules="1-B-street-spr4-v1",
        )


V7_MENU = ActionMenuV7()


def draw_action(hand, stream, probabilities):
    k = sum(
        s == hand.street and seat == hand.actor and kind < 5
        for kind, s, seat, *_ in hand.packed_history
    )
    payload = f"chip-eval-v1/{stream}/{hand.actor}/{hand.street}/{k}".encode()
    u = (int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") >> 11) / 2**53
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Invalid masked policy")
    return int(np.searchsorted(p.cumsum(), u * p.sum(), side="right"))
