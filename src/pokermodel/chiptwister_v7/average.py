"""On-policy natural replay, mixed-generation distillation and exact validation."""

import math
from copy import deepcopy

import numpy as np
import torch
from torch.nn.functional import pad

from pokermodel.constants import ACTION_TYPES

from . import SCHEMA
from .actions import V7_MENU
from .combinations import public_replay
from .features import batch, legal_features
from .router import V7Router
from .trainer import save_torch

WINDOW = 80
CAPACITY = 2_000_000
EPOCHS = 3


def generations(update):
    return range(max(101, update - WINDOW + 1), update + 1)


def shard_path(online, u):
    return online / f"u{u:03}/natural-u{u:03}.pt"


def record_natural(online, update, rows):
    if update < 101:
        return None
    if not rows or not all(row.natural for row in rows):
        raise ValueError("Average replay requires exclusively natural decisions")
    rng = np.random.default_rng(770101 + update)
    count = min(len(rows), CAPACITY // WINDOW)
    ids = rng.choice(len(rows), count, replace=False)
    selected = [rows[i] for i in ids]
    shard = dict(
        x=batch([r.features for r in selected], "cpu"),
        p=torch.from_numpy(np.stack([r.policy for r in selected])),
        reach=torch.tensor([r.reach for r in selected], dtype=torch.float32),
    )
    save_torch(shard_path(online, update), shard)
    if update - WINDOW >= 101:
        shard_path(online, update - WINDOW).unlink(missing_ok=True)
    return {"generations": len(generations(update)), "sampled_nodes": count, "seen": len(rows)}


def mixed_batch(shards, rng, size, device):
    allocation = np.full(len(shards), size // len(shards))
    allocation[rng.permutation(len(shards))[: size % len(shards)]] += 1
    parts = []
    for shard, n in zip(shards, allocation, strict=True):
        ids = rng.integers(len(shard["p"]), size=n)
        parts.append(({k: t[ids] for k, t in shard["x"].items()}, shard["p"][ids]))
    width = max(x["events"].shape[1] for x, _ in parts)
    inputs = {}
    for key in parts[0][0]:
        blocks = []
        for x, _ in parts:
            t = x[key]
            if key in ("events", "event_mask"):
                diff = width - t.shape[1]
                t = pad(t, (0, 0, 0, diff) if key == "events" else (0, diff))
            blocks.append(t)
        inputs[key] = torch.cat(blocks).to(device)
    return (
        inputs,
        torch.cat([p for _, p in parts]).to(device),
    )


def exact_mixture(hands, checkpoints, device):
    rows, sites = [], []
    for hand in hands:
        hero = hand.actor
        row = len(rows)
        rows.append(legal_features(hand))
        earlier = []
        replay = public_replay(hand)
        replay.players[hero].hole = hand.players[hero].hole.copy()
        for kind, street, seat, target, *_ in hand.packed_history:
            if kind >= len(ACTION_TYPES):
                continue
            label = ACTION_TYPES[kind]
            if street and seat == hero:
                slot = V7_MENU.nearest_slot(replay, label, target)
                if slot is None or V7_MENU.targets(replay)[slot] != target:
                    raise ValueError("Undefined own reach at an off-menu action")
                earlier.append((len(rows), slot))
                rows.append(legal_features(replay))
            replay.play(label, target)
        sites.append((row, earlier))
    x = batch(rows, device)
    mass = np.zeros((len(sites), V7_MENU.size))
    for path in checkpoints:
        model = V7Router.load(path, device).actor
        with torch.inference_mode():
            pred = (
                torch.cat(
                    [
                        model.probabilities({k: t[i : i + 256] for k, t in x.items()})
                        for i in range(0, len(rows), 256)
                    ]
                )
                .cpu()
                .numpy()
            )
        for j, (row, earlier) in enumerate(sites):
            mass[j] += np.prod([pred[i, a] for i, a in earlier]) * pred[row]
    return mass / mass.sum(1, keepdims=True)


def fit_average(online, update, actor, device, *, hands):
    gens = list(generations(update))
    if not gens:
        raise ValueError("Average disabled through u100")
    shards = [torch.load(shard_path(online, u), mmap=True, weights_only=True) for u in gens]
    model = deepcopy(actor).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    steps = EPOCHS * math.ceil(sum(len(s["p"]) for s in shards) / 512)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    rng = np.random.default_rng(770200 + update)
    for _ in range(steps):
        x, target = mixed_batch(shards, rng, 512, device)
        log_p = model(x).masked_fill(~x["mask"], -1e9).log_softmax(-1)
        # Each generation contributes equally. Within it natural visitation already
        # includes the acting player's reach; the stored reach is diagnostic only.
        loss = -(target * log_p).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    model.eval()
    # A natural shard from u represents the policy which collected it, i.e. u-1.
    teacher = exact_mixture(hands, [online / f"u{u - 1:03}/current.pt" for u in gens], device)
    router = V7Router(model, device)
    student = np.concatenate(
        [router.policies(hands[i : i + 256]) for i in range(0, len(hands), 256)]
    )
    tv = float(np.abs(teacher - student).sum(1).mean() / 2)
    metrics = dict(
        val_tv=tv,
        active_gens=len(gens),
        mean_generations_per_batch=len(gens),
        epochs=EPOCHS,
        validation_roots=len({h.seed for h in hands}),
        passed=tv <= 0.025,
    )
    if not metrics["passed"]:
        raise ValueError(f"Distillation failed validation: {metrics}")
    folder = online / f"u{update:03}"
    save_torch(
        folder / "average.pt",
        dict(
            schema=SCHEMA,
            menu_spec=V7_MENU.spec(),
            actor=model.state_dict(),
            round=update,
            validation=metrics,
        ),
    )
    return model, metrics
