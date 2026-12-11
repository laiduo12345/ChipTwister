"""Versioned, public-state-only Fullhouse HTTP contract."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Chips = Annotated[str, Field(pattern=r"^(0|[1-9]\d*)$", max_length=24)]
Card = Annotated[str, Field(pattern=r"^[2-9TJQKA][cdhs]$")]
AbstractAction = Literal["FOLD", "CHECK_CALL", "BET_50", "BET_POT", "ALL_IN"]
ABSTRACT_ACTIONS = ("FOLD", "CHECK_CALL", "BET_50", "BET_POT", "ALL_IN")
FEATURE_VERSION = "fullhouse-51-v1"
MAPPING_VERSION = "nine-max-top-five-v1"
MODEL_VERSION = "fullhouse-e504793d"


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Player(Wire):
    stack: Chips
    streetContribution: Chips
    totalContribution: Chips
    folded: bool
    allIn: bool


class HistoryAction(Wire):
    playerIndex: Annotated[int, Field(ge=0, le=8)]
    actionType: Literal["FOLD", "CHECK", "CALL", "BET", "RAISE", "ALL_IN"]
    targetContribution: Chips


class PlainLegal(Wire):
    type: Literal["fold", "check"]


class CallLegal(Wire):
    type: Literal["call"]
    amount: Chips


class SizedLegal(Wire):
    type: Literal["bet", "raise"]
    minTo: Chips
    maxTo: Chips


class AllInLegal(Wire):
    type: Literal["all-in"]
    to: Chips
    amount: Chips
    normalizedAs: Literal["call", "bet", "raise"]


LegalAction = Annotated[
    PlainLegal | CallLegal | SizedLegal | AllInLegal, Field(discriminator="type")
]


class State(Wire):
    street: Literal["FLOP", "TURN", "RIVER"]
    bigBlind: Chips
    holeCards: tuple[Card, Card]
    communityCards: Annotated[list[Card], Field(min_length=3, max_length=5)]
    pot: Chips
    currentBet: Chips
    minFullRaiseIncrement: Chips
    # Players are dealt seats in clockwise order, starting with the button.
    players: Annotated[list[Player], Field(min_length=2, max_length=9)]
    heroIndex: Annotated[int, Field(ge=0, le=8)]
    actions: Annotated[list[HistoryAction], Field(max_length=500)]
    legalActions: Annotated[list[LegalAction], Field(min_length=1, max_length=6)]

    @model_validator(mode="after")
    def coherent(self) -> "State":
        if self.heroIndex >= len(self.players):
            raise ValueError("heroIndex is outside players")
        if any(a.playerIndex >= len(self.players) for a in self.actions):
            raise ValueError("action index is outside players")
        if int(self.bigBlind) <= 0 or int(self.minFullRaiseIncrement) <= 0:
            raise ValueError("blind and raise increment must be positive")
        if len(self.communityCards) != {"FLOP": 3, "TURN": 4, "RIVER": 5}[self.street]:
            raise ValueError("board does not match street")
        cards = [*self.holeCards, *self.communityCards]
        if len(set(cards)) != len(cards):
            raise ValueError("duplicate cards")
        hero = self.players[self.heroIndex]
        if hero.folded or hero.allIn or int(hero.stack) <= 0:
            raise ValueError("hero cannot act")
        if len({a.type for a in self.legalActions}) != len(self.legalActions):
            raise ValueError("duplicate legal action type")
        for action in self.legalActions:
            if isinstance(action, SizedLegal) and int(action.minTo) > int(action.maxTo):
                raise ValueError("invalid legal range")
        return self


class PolicyRequest(Wire):
    schemaVersion: Literal["fullhouse-policy-v1"] = "fullhouse-policy-v1"
    requestId: Annotated[str, Field(min_length=1, max_length=128)]
    budgetMs: Annotated[int, Field(ge=1, le=5000)]
    state: State


class PlainAction(Wire):
    type: Literal["fold", "check", "call", "all-in"]


class SizedAction(Wire):
    type: Literal["bet", "raise"]
    to: Chips


DecisionAction = Annotated[PlainAction | SizedAction, Field(discriminator="type")]


class PolicyCandidate(Wire):
    action: DecisionAction
    probability: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    abstractActions: Annotated[list[AbstractAction], Field(min_length=1, max_length=5)]


class PolicyResponse(Wire):
    schemaVersion: Literal["fullhouse-policy-v1"] = "fullhouse-policy-v1"
    requestId: str
    modelVersion: Literal["fullhouse-e504793d"] = MODEL_VERSION
    featureVersion: Literal["fullhouse-51-v1"] = FEATURE_VERSION
    mappingVersion: Literal["nine-max-top-five-v1"] = MAPPING_VERSION
    mappedNineMax: bool
    activePlayers: Annotated[int, Field(ge=1, le=9)]
    elapsedMs: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    candidates: Annotated[list[PolicyCandidate], Field(min_length=1, max_length=5)]

    @model_validator(mode="after")
    def normalized(self) -> "PolicyResponse":
        if abs(sum(c.probability for c in self.candidates) - 1) > 1e-5:
            raise ValueError("probabilities must sum to one")
        return self
