"""Arena transitions and the frozen Fullhouse action abstraction used by both players."""

from copy import copy
from functools import lru_cache

import eval7
import numpy as np

from pokermodel.constants import EVENT_TYPES
from pokermodel.fullhouse.encoding import round_half_even
from pokermodel.rules import COMBOS as CARD_PAIRS
from pokermodel.rules import DECK
from pokermodel.simulation import Hand

COMBOS = np.asarray(CARD_PAIRS, dtype=np.int16)
EVAL = {c: eval7.Card(c) for c in DECK}


def hand_class(a: int, b: int) -> int:
    hi, lo = max(a // 4, b // 4), min(a // 4, b // 4)
    return hi * 13 + lo if a % 4 == b % 4 else lo * 13 + hi


CLASSES = np.array([hand_class(int(a), int(b)) for a, b in COMBOS], dtype=np.int16)


@lru_cache(maxsize=16384)
def rank(hole: tuple[str, str], board: tuple[str, ...]) -> int:
    return eval7.evaluate([EVAL[c] for c in (*hole, *board)])


class TreeHand(Hand):
    packed_history = ()

    def event(self, **fields):
        super().event(**fields)
        kind = fields.get("action", fields["type"])
        self.packed_history += (
            (
                EVENT_TYPES.index(kind),
                self.street,
                int(fields["playerId"][1:]) if "playerId" in fields else 9,
                int(fields.get("to", fields.get("amount", 0))),
                int(fields.get("additionalChips", fields.get("amount", 0))),
                sum(p.total for p in self.players.values()),
            ),
        )

    def fork(self):
        child = copy(self)
        child.players = {s: copy(p) for s, p in self.players.items()}
        child.board = self.board.copy()
        child.pending = self.pending.copy()
        child.history = self.history.copy()
        child.payouts = []
        return child

    def showdown_rank(self, player):
        return rank(tuple(player.hole), tuple(self.board))

    def play(self, kind, target):
        self._apply_projected(kind, target)


def bounds(h):
    p = h.players[h.actor]
    top = p.street + p.stack
    owing = max(0, h.current_bet - p.street)
    responding = any(q.seat != p.seat and not q.folded and q.stack for q in h.players.values())
    reopened = not p.acted or h.current_bet - p.faced >= h.min_raise
    aggressive = responding and reopened and top > h.current_bet
    return owing, top, aggressive


def menu(h):
    """Returns five target contributions, with -1 marking an unavailable abstract action."""
    p = h.players[h.actor]
    owing, top, aggressive = bounds(h)
    result = [p.street if owing else -1, min(top, h.current_bet) if owing else p.street, -1, -1, -1]
    if aggressive:
        pot = sum(q.total for q in h.players.values())
        called_pot = pot + owing
        for slot, increment in ((2, round_half_even(called_pot)), (3, called_pot)):
            target = p.street + owing + increment
            if increment >= max(h.min_raise, h.bb) and target < top:
                result[slot] = target
        opp = max(q.stack for q in h.players.values() if q.seat != p.seat and not q.folded)
        if min(p.stack, opp) * 100 < 4 * max(pot * 100, h.bb):
            result[4] = top
    return result


def action_kind(h, i):
    if i == 0:
        return "FOLD"
    if i == 1:
        return "CALL" if h.current_bet > h.players[h.actor].street else "CHECK"
    return "RAISE" if h.current_bet else "BET"


class CheckedHand(TreeHand):
    """Validate exact targets before applying a policy action."""

    def play(self, kind, target):
        if self.terminal or self.actor is None:
            raise AssertionError("Attempted a post-terminal action")
        hero = self.players[self.actor]
        owed, top, aggressive = bounds(self)
        if kind == "FOLD":
            legal = owed > 0 and target == hero.street
        elif kind == "CHECK":
            legal = owed == 0 and target == hero.street
        elif kind == "CALL":
            legal = owed > 0 and target == min(self.current_bet, top)
        else:
            expected = "RAISE" if self.current_bet else "BET"
            threshold = self.current_bet + max(self.min_raise, self.bb)
            legal = (
                kind == expected
                and aggressive
                and self.current_bet < target <= top
                and (target == top or target >= threshold)
            )
        if not legal:
            raise AssertionError(
                f"Illegal {kind} {target} at seed {self.seed}, street {self.street}, "
                f"seat {self.actor}"
            )
        super().play(kind, target)


def play_slot(hand, slot):
    target = menu(hand)[slot]
    if target < 0:
        raise AssertionError(f"Unavailable action slot {slot} at seed {hand.seed}")
    hand.play(action_kind(hand, slot), target)
