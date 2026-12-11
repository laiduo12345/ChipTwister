"""Deterministic snapshot checks. Complete-history replay is a later milestone."""

import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .constants import MAX_CHIPS, STREETS
from .contracts import Action, EvaluationRequest, LegalActions, Player, State
from .errors import EvaluationError

DECK = tuple(rank + suit for rank in "23456789TJQKA" for suit in "cdhs")
CARD_INDEX = {card: i for i, card in enumerate(DECK)}
COMBOS = tuple(combinations(range(52), 2))
COMBO_MASKS = tuple((1 << i) | (1 << j) for i, j in COMBOS)


def combo_index(cards: list[str]) -> int:
    i, j = sorted(CARD_INDEX[c] for c in cards)
    if i == j:
        raise EvaluationError("INVALID_STATE", "A hand must contain two different cards.")
    return i * (103 - i) // 2 + j - i - 1


def require(condition: bool, message: str, path: str = "/state") -> None:
    if not condition:
        raise EvaluationError("INVALID_STATE", message, path=path)


def deadline_check(deadline: float, code: str = "DEADLINE_EXCEEDED") -> None:
    if time.monotonic() >= deadline:
        raise EvaluationError(code, "The request budget has been exhausted.", 504)


def can_raise(player: Player, state: State) -> bool:
    return player.status == "ACTIVE" and (
        not player.actedThisStreet
        or int(state.currentBet) - int(player.lastFacedBet) >= int(state.minFullRaiseIncrement)
    )


def expected_legal(state: State, hero: Player) -> LegalActions:
    c, stack, bet = int(hero.streetCommitted), int(hero.stack), int(state.currentBet)
    maximum = c + stack
    owing = bet > c
    aggressive = None
    responding = any(p.id != hero.id and p.status == "ACTIVE" for p in state.players)
    if responding and maximum > bet and can_raise(hero, state):
        minimum = int(state.bigBlind) if bet == 0 else bet + int(state.minFullRaiseIncrement)
        aggressive = {
            "type": "BET" if bet == 0 else "RAISE",
            "minTo": str(minimum) if maximum >= minimum else None,
            "maxTo": str(maximum) if maximum >= minimum else None,
            "allInTo": str(maximum),
        }
    return LegalActions.model_validate(
        {
            "fold": owing,
            "check": not owing,
            "callTo": str(min(bet, maximum)) if owing else None,
            "aggressive": aggressive,
        }
    )


def validate_state(req: EvaluationRequest) -> list[Player]:
    state = req.state
    players = sorted(state.players, key=lambda p: (p.seat - state.buttonSeat) % 9)
    ids, seats = {p.id for p in players}, {p.seat for p in players}
    require(len(ids) == len(players) == len(seats), "Player IDs and seats must be unique.")
    require(
        state.heroId == state.actingPlayerId and state.heroId in ids,
        "The evaluated player must be the acting player.",
    )
    require(
        {state.buttonSeat, state.smallBlindSeat, state.bigBlindSeat} <= seats
        and state.smallBlindSeat != state.bigBlindSeat,
        "Invalid button or blind seats.",
    )
    if len(players) == 2:
        require(state.buttonSeat == state.smallBlindSeat, "Heads-up button must post small blind.")
    else:
        require(
            players[1].seat == state.smallBlindSeat and players[2].seat == state.bigBlindSeat,
            "Blind seats must follow the button.",
        )
    amounts = [
        int(state.smallBlind),
        int(state.bigBlind),
        int(state.pot),
        int(state.currentBet),
        int(state.minFullRaiseIncrement),
    ]
    for p in players:
        amounts.extend(
            int(getattr(p, f))
            for f in ("initialStack", "stack", "streetCommitted", "totalCommitted", "lastFacedBet")
        )
    amounts.extend(int(getattr(p, f)) for p in state.pots for f in ("cap", "amount"))
    if max(amounts) > MAX_CHIPS or sum(int(p.initialStack) for p in players) > MAX_CHIPS:
        raise EvaluationError(
            "NUMERIC_RANGE_UNSUPPORTED", "Chip values exceed the supported range."
        )
    require(0 < int(state.smallBlind) < int(state.bigBlind), "Invalid blind amounts.")
    require(
        int(state.minFullRaiseIncrement) >= int(state.bigBlind), "Invalid full raise increment."
    )
    require(
        len(state.board) == (0, 3, 4, 5)[STREETS.index(state.street)],
        "Board size does not match the street.",
    )
    visible = state.holeCards + state.board
    require(len(visible) == len(set(visible)), "Visible cards must be distinct.")
    require(sum(p.status != "FOLDED" for p in players) >= 2, "Terminal states cannot be evaluated.")
    for p in players:
        require(
            int(p.initialStack) > 0 and int(p.initialStack) == int(p.stack) + int(p.totalCommitted),
            "Player chips must be conserved.",
        )
        require(int(p.streetCommitted) <= int(p.totalCommitted), "Street chips exceed total chips.")
        require(p.status != "ACTIVE" or int(p.stack) > 0, "An active player must have chips.")
        require(p.status != "ALL_IN" or int(p.stack) == 0, "An all-in player cannot have chips.")
        require(
            int(p.lastFacedBet) <= int(state.currentBet)
            and (p.actedThisStreet or p.lastFacedBet == "0"),
            "Invalid previous action baseline.",
        )
    hero = next(p for p in players if p.id == state.heroId)
    require(hero.status == "ACTIVE", "The acting player must be active.")
    contributions = [int(p.totalCommitted) for p in players]
    require(int(state.pot) == sum(contributions), "Pot must equal all net contributions.")
    maximum = max(int(p.streetCommitted) for p in players)
    if state.street == "PREFLOP":
        maximum = max(maximum, int(state.bigBlind))
    require(int(state.currentBet) == maximum, "Current bet does not match street contributions.")
    caps = sorted(set(contributions) - {0})
    require([int(p.cap) for p in state.pots] == caps, "Pot caps must match contribution layers.")
    previous = 0
    for pot in state.pots:
        cap = int(pot.cap)
        eligible = {p.id for p in players if int(p.totalCommitted) >= cap and p.status != "FOLDED"}
        require(
            len(pot.eligiblePlayerIds) == len(set(pot.eligiblePlayerIds))
            and set(pot.eligiblePlayerIds) == eligible
            and bool(eligible),
            "Invalid pot eligibility.",
        )
        require(
            int(pot.amount) == (cap - previous) * sum(c >= cap for c in contributions),
            "Pot layer amount is inconsistent.",
        )
        previous = cap
    expected = expected_legal(state, hero)
    # A caller may omit a redundant all-in boundary when maxTo already has that effect.
    actual = state.legalActions.model_copy(deep=True)
    if actual.aggressive and actual.aggressive.maxTo and actual.aggressive.allInTo is None:
        actual.aggressive.allInTo = actual.aggressive.maxTo
    require(
        actual == expected,
        "Legal action boundaries disagree with the snapshot.",
        "/state/legalActions",
    )
    require(
        expected.callTo is not None or expected.aggressive is not None,
        "Automatic runout states do not need an evaluation.",
    )
    return players


def validate_history(req: EvaluationRequest) -> None:
    if req.history.complete:
        raise EvaluationError(
            "UNSUPPORTED_INPUT_MODE",
            "Complete-history replay is not implemented in bootstrap 0.1.",
            path="/history/complete",
        )
    ids = {p.id for p in req.state.players}
    previous, previous_street = 0, 0
    deals: set[str] = set()
    board_parts = {
        "FLOP": req.state.board[:3],
        "TURN": req.state.board[3:4],
        "RIVER": req.state.board[4:5],
    }
    for event in req.history.events:
        require(event.seq > previous, "History sequence must strictly increase.", "/history/events")
        street = STREETS.index(getattr(event, "street", "PREFLOP"))
        require(
            previous_street <= street <= STREETS.index(req.state.street),
            "History streets are inconsistent.",
            "/history/events",
        )
        if event.type == "DEAL_BOARD":
            require(
                event.street not in deals and event.cards == board_parts[event.street],
                "History board disagrees with the snapshot.",
                "/history/events",
            )
            deals.add(event.street)
        else:
            require(event.playerId in ids, "Unknown historical player.", "/history/events")
            for key in ("to", "additionalChips", "potAfter", "amount"):
                if hasattr(event, key) and int(getattr(event, key)) > MAX_CHIPS:
                    raise EvaluationError(
                        "NUMERIC_RANGE_UNSUPPORTED", "History amount is too large."
                    )
            if event.type == "ACTION":
                require(
                    int(event.additionalChips) <= int(event.to)
                    and int(event.potAfter) >= int(event.additionalChips),
                    "Historical action amounts are inconsistent.",
                    "/history/events",
                )
                require(
                    event.action not in ("FOLD", "CHECK") or event.additionalChips == "0",
                    "Passive history actions cannot add chips.",
                    "/history/events",
                )
        previous, previous_street = event.seq, street


def candidate_actions(req: EvaluationRequest) -> list[Action]:
    s = req.state
    hero = next(p for p in s.players if p.id == s.heroId)
    legal = s.legalActions
    passive = []
    for action, enabled, to in (
        ("FOLD", legal.fold, hero.streetCommitted),
        ("CHECK", legal.check, hero.streetCommitted),
        ("CALL", legal.callTo is not None, legal.callTo),
    ):
        if enabled:
            passive.append(Action(id=f"{action}_{to}", type=action, to=to))
    generated = "candidateActions" not in req.model_fields_set
    if generated:
        result = passive.copy()
        ag = legal.aggressive
        if ag:
            targets = set()
            if ag.minTo is not None:
                low, high = int(ag.minTo), int(ag.maxTo)
                targets.update((low, high))
                call = min(int(hero.stack), max(0, int(s.currentBet) - int(hero.streetCommitted)))
                scale = int(s.pot) + (call if ag.type == "RAISE" else 0)
                base = int(s.currentBet) if ag.type == "RAISE" else int(hero.streetCommitted)
                for fraction in (25, 33, 50, 67, 100, 150, 200):
                    target = base + (scale * fraction + 50) // 100
                    targets.add(min(high, max(low, target)))
            if ag.allInTo is not None:
                targets.add(int(ag.allInTo))
            result.extend(
                Action(id=f"{ag.type}_{to}", type=ag.type, to=str(to)) for to in sorted(targets)
            )
    else:
        result = req.candidateActions
    seen_ids, seen_effects = set(), set()
    for i, action in enumerate(result):
        valid = False
        if action.type in ("FOLD", "CHECK", "CALL"):
            valid = any(action.type == p.type and action.to == p.to for p in passive)
        elif legal.aggressive and action.type == legal.aggressive.type:
            ag = legal.aggressive
            valid = action.to == ag.allInTo or (
                ag.minTo is not None and int(ag.minTo) <= int(action.to) <= int(ag.maxTo)
            )
        if not valid or action.id in seen_ids or (action.type, action.to) in seen_effects:
            raise EvaluationError(
                "ILLEGAL_CANDIDATE",
                "Candidate is invalid or duplicated.",
                path=f"/candidateActions/{i}",
            )
        seen_ids.add(action.id)
        seen_effects.add((action.type, action.to))
    if not all((p.type, p.to) in seen_effects for p in passive):
        raise EvaluationError("ILLEGAL_CANDIDATE", "All legal passive actions must be included.")
    return result


@dataclass
class Prepared:
    request: EvaluationRequest
    players: list[Player]
    actions: list[Action]
    ranges: np.ndarray
    warnings: list[str]


def prepare(req: EvaluationRequest, deadline: float) -> Prepared:
    deadline_check(deadline)
    players = validate_state(req)
    validate_history(req)
    actions = candidate_actions(req)
    entries = {r.playerId: r for r in req.ranges}
    if len(entries) != len(req.ranges) or not set(entries) <= {
        p.id for p in players if p.status != "FOLDED"
    }:
        raise EvaluationError("INFEASIBLE_RANGES", "Ranges must refer to unique nonfolded players.")
    board_mask = sum(1 << CARD_INDEX[c] for c in req.state.board)
    hero_mask = sum(1 << CARD_INDEX[c] for c in req.state.holeCards)
    compatible = np.array([not mask & board_mask for mask in COMBO_MASKS])
    ranges = np.zeros((len(players), 1326), dtype=np.float32)
    warnings = ["UNVALIDATED_DOMAIN", "PARTIAL_HISTORY"]
    supports = []
    for i, player in enumerate(players):
        if player.status == "FOLDED":
            continue
        if player.id in entries:
            values = np.zeros(1326, dtype=np.float64)
            seen = set()
            for w in entries[player.id].weights:
                idx = combo_index(w.cards)
                if idx in seen:
                    raise EvaluationError("INFEASIBLE_RANGES", "Duplicate hand combination.")
                seen.add(idx)
                values[idx] = w.weight
            values *= compatible
            maximum = values.max()
            if maximum <= 0:
                raise EvaluationError("INFEASIBLE_RANGES", "Range has no board-compatible mass.")
            values /= maximum
        else:
            values = compatible.astype(np.float64)
            warnings.append("RANGE_DEFAULTED")
        values /= values.sum()
        ranges[i] = values.astype(np.float32)
        if player.id == req.state.heroId:
            if values[combo_index(req.state.holeCards)] == 0:
                warnings.append("HERO_OUTSIDE_RANGE_SUPPORT")
        else:
            masks = [
                COMBO_MASKS[k] for k in np.flatnonzero(values > 0) if not COMBO_MASKS[k] & hero_mask
            ]
            if not masks:
                raise EvaluationError("INFEASIBLE_RANGES", "An opponent range conflicts with hero.")
            supports.append(masks)
    supports.sort(key=len)
    attempts = 0

    def feasible(index: int, used: int) -> bool:
        nonlocal attempts
        if index == len(supports):
            return True
        for mask in supports[index]:
            attempts += 1
            if attempts % 128 == 0:
                deadline_check(deadline, "RANGE_VALIDATION_TIMEOUT")
            if not used & mask and feasible(index + 1, used | mask):
                return True
        return False

    if not feasible(0, board_mask | hero_mask):
        raise EvaluationError(
            "INFEASIBLE_RANGES", "No collision-free joint range assignment exists."
        )
    deadline_check(deadline)
    return Prepared(req, players, actions, ranges, list(dict.fromkeys(warnings)))
