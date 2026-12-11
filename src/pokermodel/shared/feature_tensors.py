"""Shared public feature extraction and batching."""

import numpy as np
import torch

from .observations import observe, public_features

# Chip quantities in the shared 51-vector are encoded only in this adapter.
CHIP_COLUMNS = [27, 28, *range(31, 36), 39, 40, 43, 44]


def suit_order(cards, other=()):
    signatures = [[0] * 5 for _ in range(4)]
    for card, role in zip(
        (*cards, *other), (*[0, 0, 1, 1, 1, 2, 3][: len(cards)], *([4] * len(other))), strict=True
    ):
        signatures[card % 4][role] |= 1 << (card // 4)
    return np.argsort(sorted(range(4), key=signatures.__getitem__, reverse=True))


def card_grid(cards, other=()):
    order = suit_order(cards, other)
    grid = np.zeros((6, 4, 13), np.float32)
    for i, card in enumerate(cards):
        role = 0 if i < 2 else 1 if i < 5 else i - 3
        suit, rank = order[card % 4], card // 4
        grid[role, suit, rank] = grid[5, suit, rank] = 1
        if i >= 2:
            grid[4, suit, rank] = 1
    return grid


def public_feature_tensors(hand):
    o = observe(hand)
    n, bb, pot = len(o.players), o.bb, max(o.pot, 1)
    hero = o.hero
    seats = np.zeros((9, 8), np.float32)
    seat_mask = np.arange(9) < n
    for s, (_, stack, committed, total, folded, acted, _) in enumerate(o.players):
        seats[s] = [
            np.log1p(stack / bb),
            np.log1p(total / bb),
            committed / pot,
            folded,
            stack == 0,
            s == hero,
            (s - hand.button) % n / n,
            acted,
        ]
    to_call = max(0, o.bet - o.players[hero, 2])
    targets = np.asarray(o.targets)
    mask = targets >= 0
    adds = np.maximum(0, targets - o.players[hero, 2])
    actions = np.stack(
        (
            np.arange(5) / 4,
            np.full(5, to_call / pot),
            np.log1p(adds / pot),
            (adds == o.players[hero, 1]),
            np.full(5, to_call / (pot + to_call)),
        ),
        axis=-1,
    ).astype(np.float32)
    event_rows, spent = [], np.zeros(n)
    street_sizes, aggression, last, checked, checkraises = {}, np.zeros(4), [-1] * 4, set(), set()
    for kind, street, seat, target, add, after in o.history:
        has_seat = seat < n
        if has_seat:
            spent[seat] += -add if kind == 8 else add
        remains = max(0, o.players[seat, 0] - spent[seat]) if has_seat else 0
        event_rows.append(
            [
                kind,
                street,
                (seat - hero) % n if has_seat else 9,
                np.log1p(target / bb),
                np.log1p(add / bb),
                np.log1p(max(add, 0) / max(after - add, bb)),
                np.log1p(remains / max(after, bb)),
                seat == hero,
            ]
        )
        street_sizes[street] = after
        if kind == 1:
            checked.add((street, seat))
        if kind in (3, 4):
            aggression[street] += 1
            last[street] = seat
            if (street, seat) in checked:
                checkraises.add(street)
    structure = np.asarray(
        [
            *np.log1p(aggression),
            *(s == hero for s in last),
            *(s in checkraises for s in range(4)),
            *(np.log1p(street_sizes.get(s, 0) / bb) for s in range(4)),
            n / 9,
            sum(not p.folded for p in hand.players.values()) / 9,
            o.street / 3,
            np.log1p(o.players[hero, 1] / pot),
        ],
        np.float32,
    )
    public = public_features(o)
    public[CHIP_COLUMNS] = np.log1p(public[CHIP_COLUMNS])
    public[42] = np.log1p(max(0, public[42]))  # amount owed / remaining stack
    # Chip counts originate in an int32 observation. Extremely deep legal stacks
    # can still exceed 20 after taking a logarithm in BB or stack units.
    np.minimum(seats, 20, out=seats)
    np.minimum(public, 20, out=public)
    events = np.asarray(event_rows, np.float32)
    np.minimum(events, 20, out=events)
    np.minimum(structure, 20, out=structure)
    np.minimum(actions, 20, out=actions)
    return dict(
        cards=card_grid(o.cards),
        public=public,
        seats=seats,
        seat_mask=seat_mask,
        events=events,
        structure=structure,
        actions=actions,
        mask=mask,
    )


def batch(rows, device):
    out = {}
    for key in rows[0]:
        if key == "events":
            length = max(len(r[key]) for r in rows)
            events = np.zeros((len(rows), length, 8), np.float32)
            valid = np.zeros((len(rows), length), bool)
            for i, r in enumerate(rows):
                count = len(r[key])
                events[i, :count], valid[i, :count] = r[key], True
            out[key] = torch.as_tensor(events, device=device)
            out["event_mask"] = torch.as_tensor(valid, device=device)
        else:
            out[key] = torch.as_tensor(np.stack([r[key] for r in rows]), device=device)
    return out
