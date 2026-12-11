"""Training-root replay and held-out decision probes."""

from pokermodel.shared.bank_io import KINDS
from pokermodel.shared.game import CheckedHand, menu, play_slot
from pokermodel.shared.utility import mark_root


def effective_spr(hand):
    stacks = sorted((p.stack for p in hand.players.values() if not p.folded), reverse=True)
    return stacks[1] / sum(p.total for p in hand.players.values())


def _checked_restore(record):
    seed, stacks, line, live, _, *custom = record
    deck = [custom[0][i : i + 2] for i in range(0, 104, 2)] if custom else None
    hand = CheckedHand(dict(enumerate(stacks)), 0, seed, sb=5, bb=10, deck=deck)
    for kind, target in line:
        hand.play(KINDS[kind], target)
    mark_root(hand)
    if len(hand.root_active) != live:
        raise ValueError(f"Incorrect flop composition at seed {seed}")
    return hand


def follow_checks(root, street):
    hand = root.fork()
    while not hand.terminal and hand.street < street:
        play_slot(hand, 1)
    if hand.terminal:
        raise AssertionError("Check-down did not produce an actionable probe")
    return hand


def probe_positions(root):
    for street in (1, 2, 3):
        hand = follow_checks(root, street)
        yield hand
        slot = 3 if street == 2 else 2
        if menu(hand)[slot] >= 0:
            faced = hand.fork()
            play_slot(faced, slot)
            yield faced
