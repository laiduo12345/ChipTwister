"""Adapt an existing public PokerModel request to the pinned Fullhouse representation."""

from .contracts import State


def from_request(req, *, board=None, hole=None):
    s = req.state
    players = sorted(s.players, key=lambda p: (p.seat - s.buttonSeat) % 9)
    positions = {p.id: i for i, p in enumerate(players)}
    hero = players[positions[s.heroId]]
    legal = []
    if s.legalActions.fold:
        legal.append(dict(type="fold"))
    if s.legalActions.check:
        legal.append(dict(type="check"))
    if s.legalActions.callTo is not None:
        legal.append(
            dict(type="call", amount=str(int(s.legalActions.callTo) - int(hero.streetCommitted)))
        )
    aggressive = s.legalActions.aggressive
    if aggressive:
        if aggressive.minTo is not None:
            legal.append(
                dict(type=aggressive.type.lower(), minTo=aggressive.minTo, maxTo=aggressive.maxTo)
            )
        if aggressive.allInTo is not None:
            legal.append(
                dict(
                    type="all-in",
                    to=aggressive.allInTo,
                    amount=hero.stack,
                    normalizedAs=aggressive.type.lower(),
                )
            )
    return State.model_validate(
        dict(
            street=s.street,
            bigBlind=s.bigBlind,
            pot=s.pot,
            currentBet=s.currentBet,
            minFullRaiseIncrement=s.minFullRaiseIncrement,
            heroIndex=positions[s.heroId],
            holeCards=s.holeCards if hole is None else hole,
            communityCards=s.board if board is None else board,
            players=[
                dict(
                    stack=p.stack,
                    streetContribution=p.streetCommitted,
                    totalContribution=p.totalCommitted,
                    folded=p.status == "FOLDED",
                    allIn=p.status == "ALL_IN",
                )
                for p in players
            ],
            actions=[
                dict(
                    playerIndex=positions[e.playerId], actionType=e.action, targetContribution=e.to
                )
                for e in req.history.events
                if e.type == "ACTION" and e.street == s.street
            ],
            legalActions=legal,
        )
    )
