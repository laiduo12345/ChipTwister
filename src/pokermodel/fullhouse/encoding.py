"""Authoritative state to the shipped 51-feature / 5-action representation."""

import numpy as np

from .contracts import (
    AllInLegal,
    CallLegal,
    DecisionAction,
    PlainAction,
    SizedAction,
    SizedLegal,
    State,
)
from .upstream import features as upstream


def position_slot(player_count: int, index: int) -> int:
    if player_count <= 6 or index <= 2:
        return index
    if index == player_count - 1:
        return 5
    # 7/8 handed have one HJ; nine handed folds LJ/HJ into the HJ slot.
    if index >= (6 if player_count == 9 else player_count - 2):
        return 4
    return 3


def round_half_even(value: int) -> int:
    quotient, remainder = divmod(value, 2)
    return quotient + int(bool(remainder) and bool(quotient % 2))


def project_actions(state: State) -> list[DecisionAction | None]:
    """The learned action menu intersected with caller-provided legal actions."""
    hero = state.players[state.heroIndex]
    stack, committed = int(hero.stack), int(hero.streetContribution)
    pot = int(state.pot)
    owed = max(0, int(state.currentBet) - committed)
    legal = {a.type: a for a in state.legalActions}
    result: list[DecisionAction | None] = [None] * 5
    if owed > 0 and "fold" in legal:
        result[0] = PlainAction(type="fold")
    if owed == 0 and "check" in legal:
        result[1] = PlainAction(type="check")
    elif owed > 0 and isinstance(legal.get("call"), CallLegal):
        result[1] = PlainAction(type="call")
    elif isinstance(legal.get("all-in"), AllInLegal):
        all_in = legal["all-in"]
        if all_in.normalizedAs == "call":
            result[1] = PlainAction(type="all-in")

    kind = "bet" if int(state.currentBet) == 0 else "raise"
    bounds = legal.get(kind)
    minimum_increment = max(int(state.minFullRaiseIncrement), int(state.bigBlind))
    if isinstance(bounds, SizedLegal):
        for index, increment in ((2, round_half_even(pot + owed)), (3, pot + owed)):
            target = committed + owed + increment
            if (
                increment >= minimum_increment
                and stack - owed > increment
                and int(bounds.minTo) <= target <= int(bounds.maxTo)
            ):
                result[index] = SizedAction(type=kind, to=str(target))
    all_in = legal.get("all-in")
    if isinstance(all_in, AllInLegal) and all_in.normalizedAs == kind and stack > owed:
        opponent_stack = max(
            (
                int(p.stack)
                for i, p in enumerate(state.players)
                if i != state.heroIndex and not p.folded
            ),
            default=0,
        )
        effective = min(stack, opponent_stack) if opponent_stack > 0 else stack
        # Upstream max(pot, 1) is in virtual chips: one unit = BB/100.
        if effective * 100 < 4 * max(pot * 100, int(state.bigBlind)):
            result[4] = PlainAction(type="all-in")
    if not any(a is not None for a in result):
        raise ValueError("No abstract legal actions")
    return result


def encode(state: State, equity_tables: tuple, mask: np.ndarray) -> np.ndarray:
    f = np.zeros(51, dtype=np.float32)
    ranks, suits = "23456789TJQKA", "cdhs"

    def card_index(card: str) -> int:
        return suits.index(card[1]) * 13 + ranks.index(card[0])

    c0, c1 = [card_index(c) for c in state.holeCards]
    board = [card_index(c) for c in state.communityCards]
    r0, r1, s0, s1 = c0 % 13, c1 % 13, c0 // 13, c1 // 13
    hi, lo = max(r0, r1), min(r0, r1)
    paired, suited, offsuit = equity_tables
    f[0] = paired[r0] if r0 == r1 else suited[hi, lo] if s0 == s1 else offsuit[hi, lo]
    f[1] = upstream._evaluate_hand_strength(c0, c1, board)
    street = {"FLOP": 1, "TURN": 2, "RIVER": 3}[state.street]
    fd, oesd, gutshot, outs, nut_fd = upstream.detect_draws([c0, c1], board, street)
    f[2:7] = [fd, oesd, gutshot, outs / 20, nut_fd]
    f[7:12] = [hi / 12, lo / 12, s0 == s1, r0 == r1, (hi - lo - 1) / 12 if hi != lo else 0]
    bp, bm, wet, straight = upstream.board_texture(board)
    f[12:17] = [bp, bm, sum(c % 13 > hi for c in board) / 5, wet, straight]
    f[17 + street] = 1
    f[21 + position_slot(len(state.players), state.heroIndex)] = 1

    hero = state.players[state.heroIndex]
    active = [p for p in state.players if not p.folded]
    opponents = [p for i, p in enumerate(state.players) if i != state.heroIndex and not p.folded]
    bb, pot, stack = int(state.bigBlind), int(state.pot), int(hero.stack)
    unit, minimum = 100 * bb, bb / 100
    current_bet = int(state.currentBet)
    owed = max(0, current_bet - int(hero.streetContribution))
    f[27:31] = [
        pot / unit,
        stack / unit,
        min(min(int(p.stack) for p in active) / max(pot, minimum), 10) / 10,
        owed / (pot + owed) if owed else 0,
    ]
    for i, amount in enumerate(sorted((int(p.stack) for p in opponents), reverse=True)[:5]):
        f[31 + i] = amount / unit

    highest, full_increment, count, last_raiser = 0, bb, 0, None
    for action in state.actions:
        if action.actionType not in {"BET", "RAISE", "ALL_IN"}:
            continue
        target = int(action.targetContribution)
        increase = max(0, target - highest)
        highest = max(highest, target)
        if increase >= full_increment:
            count += 1
            full_increment = increase
            last_raiser = action.playerIndex
    f[36:46] = [
        min(count, 4) / 4,
        current_bet > 0,
        last_raiser == state.heroIndex,
        int(hero.streetContribution) / unit,
        int(hero.totalContribution) / unit,
        current_bet / max(pot, minimum),
        owed / max(stack, minimum),
        max((int(p.streetContribution) for p in opponents), default=0) / unit,
        max((int(p.totalContribution) for p in opponents), default=0) / unit,
        len(active) / 6,
    ]
    f[46:51] = mask
    if not np.isfinite(f).all():
        raise ValueError("Non-finite Fullhouse input")
    return f
