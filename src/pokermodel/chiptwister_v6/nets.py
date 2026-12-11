"""Independent direct-pot actor branches and permutation-equivariant critic seats."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from pokermodel.shared.encoders import (
    Block,
    Cards,
    History,
    Seats,
    privileged_card_grid,
    project_value,
)
from pokermodel.shared.optimization import policy

from .features import FILM_WIDTH, MAX_SEATS, PUBLIC_WIDTH, SEAT_WIDTH
from .geometry import WIDTH as GEOMETRY_WIDTH
from .geometry import geometry

WIDTH = 384
SEATS_EMBED = 96


class Public(nn.Module):
    def __init__(self):
        super().__init__()
        self.cards = Cards()
        self.history = History()
        self.seats = Seats(SEAT_WIDTH, SEATS_EMBED)
        sizes = (128, 128, SEATS_EMBED, SEATS_EMBED, PUBLIC_WIDTH, 25, 6)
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


class StreetCenteredLinear(nn.Module):
    def __init__(self, in_features, out_features, street_lora_rank=0, *, street_weights=False):
        super().__init__()
        self.register_parameter(
            "weight",
            None if street_weights else nn.Parameter(torch.zeros(out_features, in_features)),
        )
        self.register_parameter(
            "street_weight",
            nn.Parameter(torch.zeros(3, out_features, in_features)) if street_weights else None,
        )
        self.street_bias = nn.Parameter(torch.zeros(3, out_features))
        self.register_buffer("mu_street", torch.zeros(3, in_features))
        self.register_buffer("pc1_axis", None)
        self.register_buffer("pc1_ratio", None)
        self.register_buffer("street_scale", None)
        if street_lora_rank:
            self.lora_a = nn.Parameter(torch.zeros(3, out_features, street_lora_rank))
            generator = torch.Generator(device="cpu").manual_seed(12345)
            self.lora_b = nn.Parameter(
                torch.randn(3, street_lora_rank, in_features, generator=generator, device="cpu")
                / math.sqrt(in_features)
            )
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, base, mu_street, street_lora_rank=0):
        result = cls(base.in_features, base.out_features, street_lora_rank).to(base.weight)
        result.weight.copy_(base.weight)
        result.street_bias.copy_(base.bias[None, :] + mu_street @ base.weight.T)
        result.mu_street.copy_(mu_street)
        return result

    def _scale_pc1(self, vector, street):
        if self.pc1_axis is not None:
            axis = self.pc1_axis[street]
            projected = (vector * axis).sum(-1, keepdim=True)
            vector = vector - (1.0 - self.pc1_ratio[street, None]) * projected * axis
        if self.street_scale is not None:
            vector = vector * self.street_scale[street, None]
        return vector

    def forward(self, hidden, street):
        # The policy sends 0-based indices for flop, turn, and river.
        centered = self._scale_pc1(hidden - self.mu_street[street], street)
        if self.street_weight is None:
            linear = F.linear(centered, self.weight)
        else:
            linear = torch.bmm(self.street_weight[street], centered.unsqueeze(-1)).squeeze(-1)
        values = linear + self.street_bias[street]
        if self.lora_a is not None:
            low_rank = torch.bmm(self.lora_b[street], centered.unsqueeze(-1))
            values = values + torch.bmm(self.lora_a[street], low_rank).squeeze(-1)
        return values

    @torch.no_grad()
    def separate_street_weights(self):
        if self.street_weight is not None:
            raise ValueError("The readout already has separate weights by street")
        weight = self.weight.detach().double().unsqueeze(0).repeat(3, 1, 1)
        if self.lora_a is not None:
            weight += torch.bmm(self.lora_a.detach().double(), self.lora_b.detach().double())
            self.lora_a = None
            self.lora_b = None
        self.street_weight = nn.Parameter(weight.to(self.weight))
        self.weight = None

    @torch.no_grad()
    def enable_pc1(self, axis, ratio):
        if self.street_weight is None or self.pc1_axis is not None:
            raise ValueError("PC1 scaling requires separate, unscaled street weights")
        axis = F.normalize(axis.double(), dim=-1)
        self.pc1_axis = axis.to(self.street_weight)
        self.pc1_ratio = ratio.to(self.street_weight)
        weight = self.street_weight.double()
        projection = (weight * axis[:, None, :]).sum(-1, keepdim=True)
        inverse_change = self.pc1_ratio.double().reciprocal() - 1.0
        self.street_weight.copy_(
            weight + inverse_change[:, None, None] * projection * axis[:, None, :]
        )

    @torch.no_grad()
    def enable_street_scale(self, scale):
        if self.street_weight is None or self.street_scale is not None:
            raise ValueError("Street scaling requires separate, unscaled street weights")
        scale = torch.as_tensor(scale, device=self.street_weight.device, dtype=torch.float64)
        if scale.shape != (3,) or not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError("Street scaling requires three positive finite values")
        self.street_scale = scale.to(self.street_weight)
        self.street_weight.copy_(self.street_weight.double() / scale[:, None, None])

    @torch.no_grad()
    def set_street_scale(self, scale):
        if self.street_weight is None or self.street_scale is None:
            raise ValueError("Updating street scaling requires existing scaled street weights")
        new_scale = torch.as_tensor(
            scale, device=self.street_scale.device, dtype=self.street_scale.dtype
        )
        if new_scale.shape != (3,) or not (torch.isfinite(new_scale) & (new_scale > 0)).all():
            raise ValueError("Street scaling requires three positive finite values")
        ratio = new_scale.double() / self.street_scale.double()
        self.street_weight.copy_(self.street_weight.double() / ratio[:, None, None])
        self.street_scale.copy_(new_scale)

    @torch.no_grad()
    def recenter(self, new_mu):
        delta = new_mu - self.mu_street
        if self.pc1_axis is not None or self.street_scale is not None:
            delta = self._scale_pc1(delta, torch.arange(len(delta), device=delta.device))
        if self.street_weight is None:
            shift = F.linear(delta, self.weight)
        else:
            shift = torch.bmm(self.street_weight, delta.unsqueeze(-1)).squeeze(-1)
        self.street_bias.add_(shift)
        if self.lora_a is not None:
            low_rank = torch.bmm(self.lora_b, delta.unsqueeze(-1))
            self.street_bias.add_(torch.bmm(self.lora_a, low_rank).squeeze(-1))
        self.mu_street.copy_(new_mu)


class OpenHead(nn.Sequential):
    def __init__(self, street_centered=False, street_lora_rank=0, *, street_weights=False):
        body = (Block(WIDTH), Block(WIDTH), nn.LayerNorm(WIDTH))
        output = (
            StreetCenteredLinear(WIDTH, 5, street_lora_rank, street_weights=street_weights)
            if street_centered
            else nn.Linear(WIDTH, 5)
        )
        super().__init__(*body, output)
        if not street_centered:
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def encode(self, shared):
        return self[2](self[1](self[0](shared)))

    def forward(self, shared, street=None):
        hidden = self.encode(shared)
        return self[3](hidden) if street is None else self[3](hidden, street)


class FacingHead(nn.Module):
    def __init__(self, street_centered=False, *, street_weights=False):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(FILM_WIDTH, 48), nn.SiLU(), nn.Linear(48, 2 * WIDTH))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.head = OpenHead(street_centered, street_weights=street_weights)

    def modulate(self, shared, context):
        scale, shift = self.film(context).chunk(2, dim=-1)
        return shared * (1 + scale) + shift

    def forward(self, shared, context, street=None):
        return self.head(self.modulate(shared, context), street)


class CenteredTanhAdapter(nn.Module):
    def __init__(self, in_features=WIDTH, hidden_features=128, out_features=5, *, seed=202600):
        super().__init__()
        # Both layers are explicitly initialized without advancing the policy RNG.
        with torch.random.fork_rng(devices=[]):
            self.w1 = nn.Linear(in_features, hidden_features, bias=False, device="cpu")
            self.w2 = nn.Linear(hidden_features, out_features, bias=False, device="cpu")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.normal_(self.w1.weight, std=1 / math.sqrt(in_features), generator=generator)
        nn.init.zeros_(self.w2.weight)
        self.register_buffer("mu_in", torch.zeros(in_features, device="cpu"))
        self.register_buffer("pc1_axis", None)
        self.register_buffer("pc1_ratio", None)

    def forward(self, hidden):
        vector = hidden - self.mu_in
        if self.pc1_axis is not None:
            projection = (vector * self.pc1_axis).sum(-1, keepdim=True)
            vector = vector - (1.0 - self.pc1_ratio) * projection * self.pc1_axis
        return self.w2(torch.tanh(self.w1(vector)))

    @torch.no_grad()
    def enable_pc1(self, axis, ratio, *, compensate=True):
        if self.pc1_axis is not None:
            raise ValueError("The street adapter is already PC1-scaled")
        if (
            axis.shape != self.mu_in.shape
            or not torch.isfinite(axis).all()
            or not axis.count_nonzero()
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            raise ValueError("A street adapter needs a finite PC1 axis and positive ratio")
        weight = self.w1.weight
        axis = F.normalize(axis.to(device=weight.device, dtype=torch.float64), dim=0)
        if compensate:
            original = weight.double()
            projection = (original @ axis)[:, None] * axis
            weight.copy_(original + (1.0 / ratio - 1.0) * projection)
        self.pc1_axis = axis.to(weight)
        self.pc1_ratio = weight.new_tensor(ratio)


class GTOPolicyNetV6(nn.Module):
    def __init__(
        self,
        street_centered=False,
        open_lora_rank=0,
        *,
        facing_street_weights=False,
        open_street_weights=False,
        adapter_hidden=0,
    ):
        super().__init__()
        self.public = Public()
        self.open_head = OpenHead(
            street_centered, open_lora_rank, street_weights=open_street_weights
        )
        self.facing_head = FacingHead(street_centered, street_weights=facing_street_weights)
        self.open_adapters = None
        self.facing_adapters = None
        if adapter_hidden:
            centers = self.open_head[2].weight.new_zeros(3, WIDTH)
            self.enable_street_adapters(centers, centers, adapter_hidden)

    @property
    def street_adapters(self):
        return self.open_adapters is not None

    @property
    def adapter_pc1(self):
        return self.street_adapters and self.open_adapters[0].pc1_axis is not None

    @torch.no_grad()
    def enable_street_adapters(self, open_mu_shared, facing_mu_modulated, hidden_features=128):
        if self.street_adapters or hidden_features <= 0:
            raise ValueError("Street adapters require a new positive hidden width")
        if any(mu.shape != (3, WIDTH) for mu in (open_mu_shared, facing_mu_modulated)):
            raise ValueError("Street adapters require three centers per menu")
        weight = self.open_head[2].weight
        for name, centers, seed in (
            ("open_adapters", open_mu_shared, 202600),
            ("facing_adapters", facing_mu_modulated, 202700),
        ):
            adapters = nn.ModuleList(
                CenteredTanhAdapter(hidden_features=hidden_features, seed=seed + street)
                for street in range(3)
            ).to(weight)
            for adapter, center in zip(adapters, centers, strict=True):
                adapter.mu_in.copy_(center)
            setattr(self, name, adapters)

    @property
    def street_centered(self):
        return isinstance(self.open_head[3], StreetCenteredLinear)

    @property
    def open_street_weights(self):
        return self.street_centered and self.open_head[3].street_weight is not None

    @property
    def open_pc1(self):
        return self.open_street_weights and self.open_head[3].pc1_axis is not None

    @property
    def facing_street_weights(self):
        return self.street_centered and self.facing_head.head[3].street_weight is not None

    @property
    def facing_pc1(self):
        return self.facing_street_weights and self.facing_head.head[3].pc1_axis is not None

    @property
    def facing_street_scale(self):
        return self.facing_street_weights and self.facing_head.head[3].street_scale is not None

    def center_readouts(self, open_mu, facing_mu, open_lora_rank):
        self.open_head[3] = StreetCenteredLinear.from_linear(
            self.open_head[3], open_mu, open_lora_rank
        )
        self.facing_head.head[3] = StreetCenteredLinear.from_linear(
            self.facing_head.head[3], facing_mu
        )
        return self

    def forward(self, x):
        shared = self.public(x)
        street = (
            x["public"][:, 18:21].argmax(1)
            if self.street_centered or self.street_adapters
            else None
        )
        legacy_street = street if self.street_centered else None
        opened = self.open_head(shared, legacy_street)
        mod_face = self.facing_head.modulate(shared, x["film"])
        faced = self.facing_head.head(mod_face, legacy_street)
        if self.street_adapters:
            for index, (open_adapter, facing_adapter) in enumerate(
                zip(self.open_adapters, self.facing_adapters, strict=True)
            ):
                rows = street == index
                opened[rows] = opened[rows] + open_adapter(shared[rows])
                faced[rows] = faced[rows] + facing_adapter(mod_face[rows])
        return torch.where(x["mask"][:, :1], faced, opened)

    def probabilities(self, x):
        return policy(self(x), x["mask"])

    def uniform(self):
        for head in (self.open_head[3], self.facing_head.head[3]):
            weight = head.weight
            if isinstance(head, StreetCenteredLinear):
                if head.lora_a is not None and head.lora_a.count_nonzero().item():
                    return False
                bias = head.street_bias
                if head.street_weight is not None:
                    weight = head.street_weight
            else:
                bias = head.bias
            if weight.count_nonzero().item() or bias.count_nonzero().item():
                return False
        if self.street_adapters:
            return not any(
                adapter.w2.weight.count_nonzero().item()
                for adapter in (*self.open_adapters, *self.facing_adapters)
            )
        return True


class PrivilegedCriticNetV6(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = Public()
        self.seats = Seats(SEAT_WIDTH + 64, SEATS_EMBED)
        self.trunk = nn.Sequential(
            nn.Linear(WIDTH + 2 * SEATS_EMBED + 12 + 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            Block(256),
            Block(256),
        )
        self.value = nn.Sequential(
            nn.Linear(256 + SEATS_EMBED + 12, 128), nn.SiLU(), nn.Linear(128, 2)
        )
        self.action = nn.Sequential(
            nn.Linear(256 + 12 + 5, 256), nn.SiLU(), Block(256), nn.Linear(256, 5)
        )
        self.register_buffer("geometry_coeff", torch.zeros(3, 2, 3, 5, GEOMETRY_WIDTH))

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
        basis, street, facing, k = geometry(x)
        q = q + (self.geometry_coeff[street, facing, k] * basis[:, None, :]).sum(2)
        return v, cost, torch.where(x["anchored"], x["anchors"], q)

    def advantage(self, x, pi):
        _, _, q = self(x, pi)
        return (q - (pi * q).sum(1, keepdim=True)).masked_fill(~x["mask"], 0.0)


def from_weights(model_type, state, device):
    if model_type is GTOPolicyNetV6:
        (
            centered,
            rank,
            facing_split,
            facing_pc1,
            street_scale,
            open_split,
            open_pc1,
            width,
            adapter_pc1,
        ) = actor_readout_layout(state)
        model = model_type(
            street_centered=centered,
            open_lora_rank=rank,
            facing_street_weights=facing_split,
            open_street_weights=open_split,
            adapter_hidden=width,
        ).to(device)
        if adapter_pc1:
            for group in ("open_adapters", "facing_adapters"):
                for street, adapter in enumerate(getattr(model, group)):
                    for attr in ("pc1_axis", "pc1_ratio"):
                        value = state[f"{group}.{street}.{attr}"]
                        setattr(adapter, attr, torch.empty_like(value, device=device))
        if open_pc1:
            for name in ("pc1_axis", "pc1_ratio"):
                value = state[f"open_head.3.{name}"]
                setattr(model.open_head[3], name, torch.empty_like(value, device=device))
        if facing_pc1 or street_scale:
            layer = model.facing_head.head[3]
            for name in ("pc1_axis", "pc1_ratio", "street_scale"):
                value = state.get(f"facing_head.head.3.{name}")
                if value is not None:
                    setattr(layer, name, torch.empty_like(value, device=device))
    else:
        model = model_type().to(device)
    model.load_state_dict(state)
    return model.eval()


def actor_readout_layout(state):
    lora_a = state.get("open_head.3.lora_a")
    adapter = state.get("open_adapters.0.w1.weight")
    return (
        "open_head.3.street_bias" in state,
        0 if lora_a is None else lora_a.shape[-1],
        "facing_head.head.3.street_weight" in state,
        "facing_head.head.3.pc1_axis" in state,
        "facing_head.head.3.street_scale" in state,
        "open_head.3.street_weight" in state,
        "open_head.3.pc1_axis" in state,
        0 if adapter is None else adapter.shape[0],
        "open_adapters.0.pc1_axis" in state,
    )
