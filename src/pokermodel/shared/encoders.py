"""Shared card, history and seat encoders."""

import torch
from torch import nn
from torch.nn import functional as F


class Cards(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(6, 24, (1, 5), padding=(0, 2)), nn.GroupNorm(4, 24), nn.SiLU()
        )
        self.by_rank = nn.Conv2d(24, 32, (4, 1))
        self.by_suit = nn.Conv2d(24, 32, (1, 13))
        self.out = nn.Linear(32 * (13 + 4), 128)

    def forward(self, x):
        x = self.local(x)
        return self.out(
            F.silu(torch.cat((self.by_rank(x).flatten(1), self.by_suit(x).flatten(1)), 1))
        )


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind, self.street, self.seat = (
            nn.Embedding(9, 8),
            nn.Embedding(4, 4),
            nn.Embedding(10, 8),
        )
        self.project = nn.Linear(25, 64)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.05, activation=F.silu, batch_first=True, norm_first=True
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.pool = nn.Linear(64, 1)
        self.out = nn.Linear(64 * 5 + 20, 128)
        self.register_buffer(
            "frequencies", 10000 ** (-torch.arange(0, 64, 2) / 64), persistent=False
        )

    def forward(self, e, mask, structure):
        street = e[:, :, 1].long()
        z = self.project(
            torch.cat(
                (
                    self.kind(e[:, :, 0].long()),
                    self.street(street),
                    self.seat(e[:, :, 2].long()),
                    e[:, :, 3:],
                ),
                -1,
            )
        )
        time = torch.arange(z.shape[1], device=z.device)
        phase = time[:, None] * self.frequencies
        z = self.encoder(
            z + torch.stack((phase.sin(), phase.cos()), -1).flatten(1), src_key_padding_mask=~mask
        )
        index = torch.arange(z.shape[0], device=z.device)
        sums = []
        for s in range(4):
            hit = (street == s) & mask
            last = torch.where(hit, time, -1).amax(1)
            sums.append(z[index, last.clamp_min(0)] * (last >= 0)[:, None])
        weights = self.pool(z).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(-1)
        return self.out(torch.cat((*sums, (z * weights[:, :, None]).sum(1), structure), 1))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class Seats(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.embed = nn.Linear(inputs, width)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                4,
                2 * width,
                dropout=0.0,
                activation=F.silu,
                batch_first=True,
                norm_first=True,
            ),
            2,
            enable_nested_tensor=False,
        )

    def forward(self, seats, mask):
        seats = seats.masked_fill(~mask[:, :, None], 0.0)
        return self.layers(self.embed(seats), src_key_padding_mask=~mask).masked_fill(
            ~mask[:, :, None], 0.0
        )


def project_value(values, live, total):
    masked = values.masked_fill(~live, 0.0)
    return masked + live * ((total - masked.sum(1)) / live.sum(1))[:, None]


def privileged_card_grid(cards):
    """Rotate public planes into the board-first suit frame of the private tokens.

    Ties in all four signatures have identical public planes, so private hand
    tie-breaks cannot change the grid.
    """
    rank_bits = 2 ** torch.arange(13, device=cards.device, dtype=torch.int64)
    signature = (cards[:, :4].long() * rank_bits).sum(-1)
    hole, flop, turn, river = signature.unbind(1)
    key = ((flop * 8192 + turn) * 8192 + river) * 8192 + hole
    order = key.argsort(dim=1, descending=True)
    return cards.gather(2, order[:, None, :, None].expand_as(cards))
