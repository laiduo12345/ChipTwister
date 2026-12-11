"""Wire contract. JSON schema is generated from these strict, versioned models."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Id = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Chips = Annotated[str, StringConstraints(pattern=r"^(0|[1-9][0-9]*)$", max_length=16)]
Card = Annotated[str, StringConstraints(pattern=r"^[2-9TJQKA][cdhs]$")]
Street = Literal["PREFLOP", "FLOP", "TURN", "RIVER"]
ActionType = Literal["FOLD", "CHECK", "CALL", "BET", "RAISE"]
Seat = Annotated[int, Field(ge=0, le=8)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Seq = Annotated[int, Field(ge=1, le=2_147_483_647)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Action(StrictModel):
    id: Id
    type: ActionType
    to: Chips


class Aggressive(StrictModel):
    type: Literal["BET", "RAISE"]
    minTo: Chips | None
    maxTo: Chips | None
    allInTo: Chips | None


class LegalActions(StrictModel):
    fold: bool
    check: bool
    callTo: Chips | None
    aggressive: Aggressive | None


class Player(StrictModel):
    id: Id
    seat: Seat
    initialStack: Chips
    stack: Chips
    streetCommitted: Chips
    totalCommitted: Chips
    status: Literal["ACTIVE", "FOLDED", "ALL_IN"]
    actedThisStreet: bool
    lastFacedBet: Chips


class Pot(StrictModel):
    cap: Chips
    amount: Chips
    eligiblePlayerIds: Annotated[list[Id], Field(min_length=1, max_length=9)]


class State(StrictModel):
    street: Street
    heroId: Id
    actingPlayerId: Id
    buttonSeat: Seat
    smallBlindSeat: Seat
    bigBlindSeat: Seat
    smallBlind: Chips
    bigBlind: Chips
    holeCards: Annotated[list[Card], Field(min_length=2, max_length=2)]
    board: Annotated[list[Card], Field(max_length=5)]
    players: Annotated[list[Player], Field(min_length=2, max_length=9)]
    pot: Chips
    currentBet: Chips
    minFullRaiseIncrement: Chips
    pots: Annotated[list[Pot], Field(min_length=1, max_length=9)]
    legalActions: LegalActions


class Deal(StrictModel):
    seq: Seq
    type: Literal["DEAL_BOARD"]
    street: Literal["FLOP", "TURN", "RIVER"]
    cards: Annotated[list[Card], Field(min_length=1, max_length=3)]


class Post(StrictModel):
    seq: Seq
    type: Literal["POST_SB", "POST_BB"]
    playerId: Id
    amount: Chips


class HistoryAction(StrictModel):
    seq: Seq
    type: Literal["ACTION"]
    street: Street
    playerId: Id
    action: ActionType
    to: Chips
    additionalChips: Chips
    potAfter: Chips


class Refund(StrictModel):
    seq: Seq
    type: Literal["REFUND"]
    street: Street
    playerId: Id
    amount: Chips


HistoryEvent = Annotated[Deal | Post | HistoryAction | Refund, Field(discriminator="type")]


class History(StrictModel):
    complete: bool
    events: Annotated[list[HistoryEvent], Field(max_length=500)]


class HandWeight(StrictModel):
    cards: Annotated[list[Card], Field(min_length=2, max_length=2)]
    weight: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class RangeEntry(StrictModel):
    playerId: Id
    weights: Annotated[list[HandWeight], Field(min_length=1, max_length=1326)]


class Style(StrictModel):
    aggression: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
    looseness: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
    maxEstimatedLossBb: Annotated[float, Field(ge=0, le=0.5, allow_inf_nan=False)]


class Options(StrictModel):
    coveragePolicy: Literal["ALLOW_ESTIMATE", "REQUIRE_VALIDATED"]
    budgetMs: Annotated[int, Field(ge=1, le=5000)]
    style: Style | None


class EvaluationRequest(StrictModel):
    schemaVersion: Literal["1.0"]
    requestId: Id
    ruleset: Literal["NLHE_STANDARD_NO_RAKE_V1"]
    objective: Literal["CHIP_EV"]
    state: State
    history: History
    ranges: Annotated[list[RangeEntry], Field(max_length=9)]
    candidateActions: Annotated[list[Action], Field(min_length=1, max_length=32)] = Field(
        default_factory=list
    )
    options: Options


class ModelInfo(StrictModel):
    artifactId: Id
    featureVersion: str
    rangeSemantics: str
    continuationId: str
    objective: Literal["CHIP_EV"]


class ActionEvaluation(Action):
    additionalChips: Chips
    isAllIn: bool
    evBb: Finite
    evPot: Finite
    baseProbability: Probability
    probability: Probability
    evSource: Literal["MODEL", "EXACT_RULE"]
    evClamped: bool


class EvaluationResponse(StrictModel):
    schemaVersion: Literal["1.0"]
    requestId: Id
    status: Literal["OK"]
    model: ModelInfo
    coverage: Literal["VALIDATED", "UNVALIDATED"]
    warnings: list[
        Literal[
            "UNVALIDATED_DOMAIN",
            "PARTIAL_HISTORY",
            "RANGE_DEFAULTED",
            "HERO_OUTSIDE_RANGE_SUPPORT",
            "EV_CLAMPED",
            "STYLE_SKIPPED_UNCERTAIN",
        ]
    ]
    candidateSource: Literal["PROVIDED", "DEFAULT"]
    actions: Annotated[list[ActionEvaluation], Field(min_length=1, max_length=32)]
    policyValueBb: Finite
    styleApplied: bool


class ErrorDetail(StrictModel):
    code: str
    path: str | None
    message: str
    retryable: bool


class ErrorResponse(StrictModel):
    schemaVersion: Literal["1.0"]
    requestId: Id | None
    status: Literal["ERROR"]
    error: ErrorDetail
