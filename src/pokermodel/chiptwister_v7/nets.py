"""End-to-end compact actor and privileged value/action critic."""

import torch
from torch import nn

from pokermodel.shared.encoders import (
    Block,
    Cards,
    History,
    Seats,
    privileged_card_grid,
    project_value,
)
from pokermodel.shared.optimization import policy

from .actions import NUM_ACTIONS
from .features import FILM_WIDTH, MAX_SEATS, PUBLIC_WIDTH, SEAT_WIDTH

WIDTH = 384
SEATS_EMBED = 96


class PublicV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.cards = Cards()
        self.history = History()
        self.seats = Seats(SEAT_WIDTH, SEATS_EMBED)
        sizes = (128, 128, SEATS_EMBED, SEATS_EMBED, PUBLIC_WIDTH, NUM_ACTIONS * 5, 6)
        self.norms = nn.ModuleList(nn.LayerNorm(size) for size in sizes)
        self.merge = nn.Sequential(nn.Linear(sum(sizes), WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())

    def forward(self, x):
        valid = x["seat_mask"]
        seats = self.seats(x["seats"], valid)
        pooled = seats.sum(1) / valid.sum(1, keepdim=True)
        parts = (
            self.cards(x["cards"]),
            self.history(x["events"], x["event_mask"], x["structure"][:, :20]),
            seats[:, 0],
            pooled,
            x["public"],
            (x["actions"] * x["mask"][:, :, None]).flatten(1),
            x["structure"][:, 20:],
        )
        return self.merge(
            torch.cat([norm(v) for norm, v in zip(self.norms, parts, strict=True)], 1)
        )


class OpenHeadV7(nn.Sequential):
    def __init__(self):
        super().__init__(
            Block(WIDTH), Block(WIDTH), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, NUM_ACTIONS)
        )
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def hidden(self, x):
        return self[2](self[1](self[0](x)))


class FacingHeadV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(FILM_WIDTH, 48), nn.SiLU(), nn.Linear(48, 2 * WIDTH))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.film_norm = nn.LayerNorm(WIDTH)
        self.head = OpenHeadV7()

    def hidden(self, shared, context):
        scale, shift = self.film(context).chunk(2, dim=-1)
        return self.head.hidden(self.film_norm(shared * (1 + scale) + shift))


class GTOPolicyNetV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = PublicV7()
        self.open_head = OpenHeadV7()
        self.facing_head = FacingHeadV7()

    def encode_public(self, x):
        return self.public(x)

    def pre_readout(self, x):
        shared = self.encode_public(x)
        return self.open_head.hidden(shared), self.facing_head.hidden(shared, x["film"])

    def forward(self, x):
        opened, faced = self.pre_readout(x)
        return torch.where(
            x["mask"][:, :1], self.facing_head.head[-1](faced), self.open_head[-1](opened)
        )

    def probabilities(self, x):
        return policy(self(x), x["mask"])


class PrivilegedCriticNetV7(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = PublicV7()
        self.seats = Seats(SEAT_WIDTH + 64, SEATS_EMBED)
        self.trunk = nn.Sequential(
            nn.Linear(WIDTH + 2 * SEATS_EMBED + 12 + NUM_ACTIONS, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            Block(WIDTH),
            Block(WIDTH),
        )
        self.value = nn.Sequential(
            nn.Linear(WIDTH + SEATS_EMBED + 12, 128), nn.SiLU(), nn.Linear(128, 2)
        )
        self.action = nn.Sequential(
            nn.Linear(WIDTH + 12 + NUM_ACTIONS, 256),
            nn.SiLU(),
            Block(256),
            nn.Linear(256, NUM_ACTIONS),
        )

    def forward(self, x, pi, *, value_only=False):
        live = x["live_mask"]
        z = self.seats(torch.cat((x["seats"], x["private"]), -1), live)
        stats = x["private"][:, :, 52:]
        ctx = self.trunk(
            torch.cat(
                (
                    self.public(x | {"cards": privileged_card_grid(x["cards"])}),
                    z[:, 0],
                    z.sum(1) / live.sum(1, keepdim=True),
                    stats[:, 0],
                    pi,
                ),
                1,
            )
        )
        values, cost = self.value(
            torch.cat((ctx[:, None].expand(-1, MAX_SEATS, -1), z, stats), -1)
        ).unbind(-1)
        v = project_value(values, live, x["live_total"])
        cost = cost.masked_fill(~live, 0)
        if value_only:
            return v, cost, None
        q = self.action(torch.cat((ctx, stats[:, 0], x["anchors"]), 1))
        return v, cost, torch.where(x["anchored"], x["anchors"], q)

    def advantage(self, x, pi):
        _, _, q = self(x, pi)
        return (q - (pi * q).sum(1, keepdim=True)).masked_fill(~x["mask"], 0.0)
