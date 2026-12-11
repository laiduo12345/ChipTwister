"""Chip-geometry features used by the V6 critic."""

import torch

WIDTH = 24


def geometry(x):
    stats = x["private"][:, :, 52:]
    owner = stats[:, 0]
    pot = owner[:, 9].clamp_min(1e-5)
    rival = stats[:, 1:, 8].masked_fill(~x["live_mask"][:, 1:], 0.0).amax(1)
    spr = (torch.minimum(owner[:, 8], rival) / pot).log1p().clamp_max(6.0)
    owe = x["actions"][:, 1, 1]
    pos = x["structure"][:, -1]
    equity = owner[:, 0] - 0.5
    base = torch.stack(
        [
            torch.ones_like(pot),
            pos,
            spr / 3,
            (spr - 1.0).relu() / 2,
            (spr - 2.0).relu() / 2,
            (spr - 3.0).relu() / 2,
            (spr - 4.0).relu() / 2,
            owe.clamp_max(3.0),
            x["mask"][:, 4].float(),
            pos * spr / 3,
            x["structure"][:, 21],
            owner[:, 7],
        ],
        1,
    )
    features = torch.cat((base, base * equity[:, None]), 1)
    street = x["public"][:, 18:21].argmax(1)
    bucket = (x["live_mask"].sum(1) - 2).clamp(0, 2)
    return features, street, x["mask"][:, 0].long(), bucket
