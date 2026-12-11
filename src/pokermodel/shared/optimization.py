"""Shared masked policies and optimization utilities."""

from collections import defaultdict

import numpy as np
import torch


def policy_kl(pi, ref):
    return (pi * (pi.clamp_min(1e-30).log() - ref.clamp_min(1e-30).log())).sum(-1)


def policy(logits, mask, exploration=0.0):
    probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    return probs * (1 - exploration) + exploration * mask / mask.sum(-1, keepdim=True)


@torch.no_grad()
def update_target(target, online, tau):
    for frozen, current in zip(target.parameters(), online.parameters(), strict=True):
        frozen.lerp_(current, tau)


@torch.no_grad()
def reset_actor_momentum(opt):
    moments = [s["exp_avg"] for s in opt.state.values() if "exp_avg" in s]
    before = max((float(t.abs().max()) for t in moments), default=0.0)
    for t in moments:
        t.zero_()
    return dict(tensors=len(moments), prior_max=before)


def fit_batches(nodes, size, rng, steps):
    groups = defaultdict(list)
    for i, row in enumerate(nodes):
        groups[row["street"], row["live"], bool(row["x"]["mask"][0])].append(i)
    sizes = np.array([len(indices) for indices in groups.values()])
    natural = sizes / sizes.sum()
    weights = np.sqrt(sizes)
    weights /= weights.sum()
    # Convex interpolation with natural frequencies preserves a 2.5x cap.
    ratio = (weights / natural).max()
    if ratio > 2.5:
        weights = natural + (weights - natural) * (1.5 / (ratio - 1))
    for _ in range(steps):
        choices = rng.multinomial(size, weights)
        yield np.concatenate(
            [rng.choice(indices, n) for indices, n in zip(groups.values(), choices, strict=True)]
        )


def exact_loss(logits, direction, mask, penalty, *, probs=None):
    if probs is None:
        probs = policy(logits, mask)
    count = mask.sum(1)
    centered = logits - (logits * mask).sum(1, keepdim=True) / count[:, None]
    objective = -(probs * direction).sum(1).mean()
    scale = ((centered.square() * mask).sum(1) / count).mean()
    return objective + penalty * scale
