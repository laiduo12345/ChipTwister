"""Small authoritative NLHE state machine for experiments, with no model knowledge.

Chip legality follows the public PokerModel ruleset, including a nominal big blind
when the big-blind player is short. PokerKit is used only for showdown evaluation.
"""

import hashlib
import random
from dataclasses import dataclass

from pokermodel.constants import MAX_CHIPS, RULESET, STREETS
from pokermodel.contracts import Action, EvaluationRequest, LegalActions, Player, State
from pokermodel.rules import (
    DECK,
    candidate_actions,
    expected_legal,
    validate_history,
    validate_state,
)


def seed_for(seed: int, *parts: object) -> int:
    value = ":".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


@dataclass
class Seat:
    id: str
    seat: int
    initial: int
    stack: int
    hole: list[str]
    street: int = 0
    total: int = 0
    folded: bool = False
    acted: bool = False
    faced: int = 0

    def public(self) -> dict:
        return dict(
            id=self.id,
            seat=self.seat,
            initialStack=str(self.initial),
            stack=str(self.stack),
            streetCommitted=str(self.street),
            totalCommitted=str(self.total),
            status="FOLDED" if self.folded else "ALL_IN" if self.stack == 0 else "ACTIVE",
            actedThisStreet=self.acted,
            lastFacedBet=str(self.faced),
        )


class Hand:
    def __init__(
        self,
        stacks: dict[int, int],
        button: int,
        seed: int,
        sb: int = 1,
        bb: int = 2,
        deck: list[str] | None = None,
    ):
        if not 2 <= len(stacks) <= 9 or button not in stacks:
            raise ValueError("A hand needs 2–9 seats and a seated button.")
        if not 0 < sb < bb or any(s <= 0 for s in stacks.values()):
            raise ValueError("Invalid blinds or stacks.")
        if any(s not in range(9) for s in stacks) or sum(stacks.values()) > MAX_CHIPS:
            raise ValueError("Invalid seats or chip range.")
        self.seed, self.sb, self.bb, self.button = seed, sb, bb, button
        self.deck = list(DECK) if deck is None else deck.copy()
        if len(self.deck) != 52 or set(self.deck) != set(DECK):
            raise ValueError("A full unique deck is required.")
        if deck is None:
            random.Random(seed).shuffle(self.deck)
        self.order = sorted(stacks)
        self.players = {s: Seat(f"p{s}", s, chips, chips, []) for s, chips in stacks.items()}
        self.starting = dict(stacks)
        self.cursor = 0
        # Deal two rounds clockwise from the button. Deck order is fully recorded for replay.
        for _ in range(2):
            for seat in self.clockwise(button):
                self.players[seat].hole.append(self.draw())
        self.board: list[str] = []
        self.street = 0
        self.history: list[dict] = []
        self.decisions: list[dict] = []
        self.payouts: list[dict] = []
        self.terminal = False
        self.actor: int | None = None
        self.current_bet = bb
        self.min_raise = bb
        self.small_seat = button if len(stacks) == 2 else self.next_seat(button)
        self.big_seat = self.next_seat(self.small_seat)
        for seat, amount, kind in (
            (self.small_seat, sb, "POST_SB"),
            (self.big_seat, bb, "POST_BB"),
        ):
            amount = min(amount, self.players[seat].stack)
            self.commit(seat, amount)
            self.event(type=kind, playerId=f"p{seat}", amount=str(amount))
        self.pending = {s for s, p in self.players.items() if p.stack > 0}
        self.advance(self.big_seat)
        self.assert_conserved()

    def clockwise(self, after: int) -> list[int]:
        return sorted(self.order, key=lambda s: (s - after - 1) % 9)

    def next_seat(self, after: int) -> int:
        return self.clockwise(after)[0]

    def draw(self) -> str:
        card = self.deck[self.cursor]
        self.cursor += 1
        return card

    def event(self, **fields) -> None:
        self.history.append(dict(seq=len(self.history) + 1, **fields))

    def commit(self, seat: int, amount: int) -> None:
        p = self.players[seat]
        if not 0 <= amount <= p.stack:
            raise ValueError("Invalid chip commitment.")
        p.stack -= amount
        p.street += amount
        p.total += amount

    def pots(self) -> list[dict]:
        result, previous = [], 0
        for cap in sorted({p.total for p in self.players.values()} - {0}):
            contributors = [p for p in self.players.values() if p.total >= cap]
            result.append(
                dict(
                    cap=str(cap),
                    amount=str((cap - previous) * len(contributors)),
                    eligiblePlayerIds=[p.id for p in contributors if not p.folded],
                )
            )
            previous = cap
        return result

    def request(self, request_id: str = "arena") -> EvaluationRequest:
        if self.terminal or self.actor is None:
            raise ValueError("Terminal or automatic state has no model request.")
        hero = self.players[self.actor]
        state = State(
            street=STREETS[self.street],
            heroId=hero.id,
            actingPlayerId=hero.id,
            buttonSeat=self.button,
            smallBlindSeat=self.small_seat,
            bigBlindSeat=self.big_seat,
            smallBlind=str(self.sb),
            bigBlind=str(self.bb),
            holeCards=hero.hole.copy(),
            board=self.board.copy(),
            players=[Player(**p.public()) for p in self.players.values()],
            pot=str(sum(p.total for p in self.players.values())),
            currentBet=str(self.current_bet),
            minFullRaiseIncrement=str(self.min_raise),
            pots=self.pots(),
            legalActions=LegalActions(fold=False, check=True, callTo=None, aggressive=None),
        )
        state.legalActions = expected_legal(
            state, next(p for p in state.players if p.id == hero.id)
        )
        req = EvaluationRequest(
            schemaVersion="1.0",
            requestId=request_id,
            ruleset=RULESET,
            objective="CHIP_EV",
            state=state,
            history={"complete": False, "events": self.history[-500:]},
            ranges=[],
            options={"coveragePolicy": "ALLOW_ESTIMATE", "budgetMs": 5000, "style": None},
        )
        validate_state(req)
        validate_history(req)
        return req

    def actions(self) -> list[Action]:
        return candidate_actions(self.request())

    def act(self, action: Action) -> None:
        req = self.request()
        # Validate arbitrary human raise sizes as well as the model's finite candidates.
        choices = [a for a in candidate_actions(req) if a.type in ("FOLD", "CHECK", "CALL")]
        if action.type in ("BET", "RAISE"):
            choices.append(action)
        if not any(a.type == action.type and a.to == action.to for a in choices):
            raise ValueError("Illegal action.")
        candidate_actions(req.model_copy(update={"candidateActions": choices}))
        self._apply_projected(action.type, int(action.to))

    def _apply_projected(self, kind: str, target: int) -> None:
        """Apply an already-validated action; also used by the offline tree walker."""
        seat = self.actor
        p = self.players[seat]
        before = self.current_bet
        delta = target - p.street
        if kind == "FOLD":
            p.folded = True
        else:
            self.commit(seat, delta)
        p.acted = True
        if kind in ("BET", "RAISE"):
            increment = target - before
            if increment >= self.min_raise:
                self.min_raise = increment
            self.current_bet = target
            self.pending.update(
                s
                for s, other in self.players.items()
                if s != seat
                and not other.folded
                and other.stack > 0
                and other.street < self.current_bet
            )
        p.faced = self.current_bet
        self.pending.discard(seat)
        self.event(
            type="ACTION",
            street=STREETS[self.street],
            playerId=p.id,
            action=kind,
            to=str(target),
            additionalChips=str(delta),
            potAfter=str(sum(x.total for x in self.players.values())),
        )
        self.advance(seat)
        self.assert_conserved()

    def refund(self) -> None:
        ranked = sorted(self.players.values(), key=lambda p: p.total, reverse=True)
        top, second = ranked[:2]
        amount = top.total - second.total
        if amount > 0:
            if top.folded or amount > top.street:
                raise AssertionError("Unmatched contribution is not refundable.")
            top.total -= amount
            top.street -= amount
            top.stack += amount
            self.event(
                type="REFUND", street=STREETS[self.street], playerId=top.id, amount=str(amount)
            )

    def advance(self, after: int) -> None:
        while True:
            live = [p for p in self.players.values() if not p.folded]
            active = [p for p in live if p.stack > 0]
            if len(live) == 1:
                self.refund()
                self.settle()
                return
            self.pending &= {p.seat for p in active}
            # A lone player never bets against only all-in opponents. They must still
            # decide whether to match an existing contribution (nominal BB included).
            if len(active) <= 1:
                self.pending &= {p.seat for p in active if p.street < self.current_bet}
            if self.pending:
                self.actor = next(s for s in self.clockwise(after) if s in self.pending)
                return
            self.refund()
            if self.street == 3:
                self.settle()
                return
            self.street += 1
            self.draw()  # burn
            cards = [self.draw() for _ in range(3 if self.street == 1 else 1)]
            self.board.extend(cards)
            self.event(type="DEAL_BOARD", street=STREETS[self.street], cards=cards)
            self.current_bet, self.min_raise = 0, self.bb
            for p in self.players.values():
                p.street, p.faced, p.acted = 0, 0, False
            active = [p for p in self.players.values() if not p.folded and p.stack > 0]
            self.pending = {p.seat for p in active} if len(active) >= 2 else set()
            after = self.button

    def showdown_rank(self, player: Seat):
        from pokerkit import StandardHighHand

        return StandardHighHand.from_game("".join(player.hole), "".join(self.board))

    def settle(self) -> None:
        live = [p for p in self.players.values() if not p.folded]
        hands = {} if len(live) == 1 else {p.id: self.showdown_rank(p) for p in live}
        by_id = {p.id: p for p in self.players.values()}
        for pot in self.pots():
            eligible = pot["eligiblePlayerIds"]
            if not eligible:
                raise AssertionError("Pot has no eligible player.")
            best = max(hands[i] for i in eligible) if hands else None
            winners = [by_id[i] for i in eligible if not hands or hands[i] == best]
            winners.sort(key=lambda p: (p.seat - self.button - 1) % 9)
            quotient, remainder = divmod(int(pot["amount"]), len(winners))
            awards = {}
            for index, p in enumerate(winners):
                award = quotient + (index < remainder)
                p.stack += award
                awards[p.id] = str(award)
            self.payouts.append(dict(**pot, awards=awards))
        self.terminal, self.actor = True, None

    def assert_conserved(self) -> None:
        total = sum(p.stack + (0 if self.terminal else p.total) for p in self.players.values())
        if total != sum(self.starting.values()) or any(p.stack < 0 for p in self.players.values()):
            raise AssertionError("Chip conservation failed.")

    def snapshot(self, reveal: bool = True, hero: int | None = None) -> dict:
        return dict(
            street=STREETS[self.street],
            board=self.board.copy(),
            button=self.button,
            actor=self.actor,
            terminal=self.terminal,
            pot=str(sum(p.total for p in self.players.values())),
            players=[
                dict(**p.public(), holeCards=p.hole.copy() if reveal or s == hero else [])
                for s, p in self.players.items()
            ],
            history=self.history.copy(),
            payouts=self.payouts.copy(),
        )

    def record(self) -> dict:
        if not self.terminal:
            raise ValueError("Only completed hands are archived.")
        return dict(
            seed=self.seed,
            button=self.button,
            smallBlind=self.sb,
            bigBlind=self.bb,
            starting={str(s): str(v) for s, v in self.starting.items()},
            deck=self.deck,
            final=self.snapshot(),
            decisions=self.decisions,
            net={str(s): str(p.stack - p.initial) for s, p in self.players.items()},
        )


def replay(record: dict, decision: int) -> Hand:
    hand = Hand(
        {int(s): int(v) for s, v in record["starting"].items()},
        record["button"],
        record["seed"],
        record["smallBlind"],
        record["bigBlind"],
        record["deck"],
    )
    actions = [e for e in record["final"]["history"] if e["type"] == "ACTION"]
    for event in actions[: max(0, decision)]:
        hand.act(Action(id="replay", type=event["action"], to=event["to"]))
    return hand
