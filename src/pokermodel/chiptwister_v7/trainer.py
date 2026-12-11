"""Deterministic round-level R-NaD with natural and synthetic decision labels."""

import math
import random
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from pokermodel.shared.bank_io import read_json, write_json
from pokermodel.shared.game import bounds
from pokermodel.shared.optimization import (
    exact_loss,
    fit_batches,
    policy,
    policy_kl,
    reset_actor_momentum,
    update_target,
)
from pokermodel.shared.utility import relative_order, stack_delta

from . import SCHEMA
from .actions import V7_MENU, draw_action
from .branch import ETA, EXACT_DEPTH, MAX_RIVER_EXACT_EDGES, Node, branch
from .features import batch, legal_features, private_features
from .nets import GTOPolicyNetV7, PrivilegedCriticNetV7

INIT_SEED = 770001
ACTOR_LR = 1e-4
CRITIC_LR = 3e-4
CRITIC_EMA = 0.25
MAX_KL = 0.008
REPEATS = 8
MC = 16
ANCHOR_PERIOD = 10
LOGIT_PENALTY = 0.001


def save_torch(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _batch_source(hands, menu, actor, device):
    rows = [legal_features(hand, menu) for hand in hands]
    with torch.inference_mode():
        p = actor.probabilities(batch(rows, device)).cpu().numpy()
    return rows, p


def _overbet(trace, round_number):
    root = trace[0].hand
    rng = random.Random(f"overbet-v7/{round_number}/{root.seed}")
    if rng.random() >= 0.25:
        return None
    choices = [row.hand for row in trace if bounds(row.hand)[0] == 0]
    rng.shuffle(choices)
    for hand in choices:
        facing = hand.fork()
        pot = sum(p.total for p in facing.players.values())
        _, top, aggressive = bounds(facing)
        ratios = (0.33, 0.75, 1.0, 1.5) if facing.street == 1 else (0.75, 1.0, 1.5, 2.0)
        wager = facing.players[facing.actor].street + round(pot * rng.choice(ratios))
        if aggressive and max(facing.bb, facing.min_raise) <= wager < top:
            facing.play("RAISE" if facing.current_bet else "BET", wager)
            if facing.terminal or not bounds(facing)[0]:
                continue
            return facing
    return None


def collect(roots, actor, menu, round_number, device, *, synthetic_facing=_overbet):
    traces = [[] for _ in roots]
    active = [(i, hand.fork()) for i, hand in enumerate(roots)]
    terminal = {}
    reaches = np.ones((len(roots), 9)) if round_number >= 101 else None
    while active:
        pending = []
        for start in range(0, len(active), 256):
            part = active[start : start + 256]
            x, p = _batch_source([hand for _, hand in part], menu, actor, device)
            for (i, hand), features, row in zip(part, x, p, strict=True):
                if features["mask"].sum() > 1:
                    reach = reaches[i, hand.actor] if reaches is not None else 1.0
                    traces[i].append(Node(hand.fork(), features, row, reach=reach))
                stream = round_number * 100_000 + i
                slot = draw_action(hand, stream, row)
                if reaches is not None:
                    reaches[i, hand.actor] *= row[slot]
                menu.play(hand, slot)
                if hand.terminal:
                    terminal[i] = stack_delta(hand)
                else:
                    pending.append((i, hand))
        active = pending
    rng = np.random.default_rng(INIT_SEED + round_number)
    nodes, natural, final_values, exposure = [], [], [], []
    for i, trace in enumerate(traces):
        if not trace:
            continue
        natural.extend(trace)
        # One decision per root keeps repeated branch labels within the common round budget.
        node = trace[rng.integers(len(trace))]
        nodes.append(node)
        seats = [s for s in relative_order(node.hand) if not node.hand.players[s].folded]
        final_values.append(np.pad(terminal[i][seats], (0, 4 - len(seats))))
        face = synthetic_facing(trace, round_number)
        if face is not None:
            exposure.append(face)
    for start in range(0, len(exposure), 256):
        chunk = exposure[start : start + 256]
        features, probs = _batch_source(chunk, menu, actor, device)
        for hand, features_row, p in zip(chunk, features, probs, strict=True):
            if features_row["mask"].sum() > 1:
                nodes.append(Node(hand, features_row, p, natural=False))
                final_values.append(np.full(4, np.nan))
    return nodes, natural, np.asarray(final_values, np.float32)


def _actor_critic_batches(nodes, menu, seed):
    rng = np.random.default_rng(seed)
    x, p, cash, penalty, q = [], [], [], [], []
    for row in nodes:
        x.append(row.features | private_features(row.hand, rng, MC, menu))
        p.append(row.policy)
        cash.append(np.pad(row.cash, (0, 4 - len(row.cash))))
        penalty.append(np.pad(row.penalty, (0, 4 - len(row.penalty))))
        q.append(row.q)
    inputs = batch(x, "cpu")
    unit = inputs["unit"][:, None]
    values = [torch.from_numpy(np.asarray(rows, np.float32)) for rows in (p, cash, penalty, q)]
    return inputs, values[0], *(a / unit for a in values[1:])


def _device_part(inputs, part, device):
    return {key: value[part].to(device) for key, value in inputs.items()}


def fit_critic(critic, optimizer, tensors, terminal, device, rng, strata):
    inputs, policies, cash, penalty, target_q = tensors
    terminal = torch.from_numpy(terminal)
    losses = []
    critic.train()
    for _ in range(2):
        for ids in fit_batches(strata, 256, rng, math.ceil(len(policies) / 256)):
            x = _device_part(inputs, ids, device)
            p = policies[ids].to(device)
            v, cost, q = critic(x, p)
            live, legal = x["live_mask"], x["mask"]
            e = (v - cash[ids].to(device)).square() + (cost - penalty[ids].to(device)).square()
            l_v = (e * live).sum(1) / live.sum(1)
            error = q - target_q[ids].to(device)
            centered = error - (p * error).sum(1, keepdim=True)
            l_q = ((centered.square() + 0.25 * error.square()) * legal).sum(1) / legal.sum(1)
            actual = terminal[ids].to(device)
            keep = actual.isfinite().all(1)
            replay = actual.nan_to_num() / x["unit"][:, None]
            terminal_error = ((v - replay).square() * live).sum(1) / live.sum(1)
            l_replay = (terminal_error * keep).sum() / keep.sum().clamp_min(1)
            loss = (l_v + 2 * l_q).mean() + 0.25 * l_replay
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))
    critic.eval()
    return float(np.mean(losses))


def _actor_loss(logits, q, mask, ref):
    p = policy(logits, mask)
    return exact_loss(logits, q, mask, LOGIT_PENALTY, probs=p) + ETA * policy_kl(p, ref).mean()


def fit_actor(actor, optimizer, anchor, critic, tensors, natural_mask, device, rng, strata, max_kl):
    inputs, old, _, _, fitted_q = tensors
    actor.train()
    origin = [p.detach().clone() for p in actor.parameters()]
    previous_opt = deepcopy(optimizer.state_dict())
    for ids in fit_batches(strata, 256, rng, max(2, math.ceil(len(old) / 256))):
        x = _device_part(inputs, ids, device)
        prior = old[ids].to(device)
        with torch.no_grad():
            ref = anchor.probabilities(x)
            q = critic.advantage(x, prior)
            branch_q = fitted_q[ids].to(device)
            centered = (branch_q - (prior * branch_q).sum(1, keepdim=True)).masked_fill(
                ~x["mask"], 0
            )
            q = torch.where(natural_mask[ids].to(device)[:, None], q, centered)
        loss = _actor_loss(actor(x), q, x["mask"], ref)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
    actor.eval()
    indices = rng.choice(len(old), min(len(old), 512), replace=False)
    reference = old[indices].to(device)
    probe = _device_part(inputs, indices, device)
    with torch.no_grad():
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            if fraction != 1:
                for param, before in zip(actor.parameters(), origin, strict=True):
                    param.lerp_(before, 0.5)
            kl = float(policy_kl(actor.probabilities(probe), reference).mean())
            if not np.isfinite(kl):
                raise FloatingPointError("Non-finite actor KL")
            if -1e-6 <= kl <= max_kl:
                return max(kl, 0.0), fraction
        for param, before in zip(actor.parameters(), origin, strict=True):
            param.copy_(before)
        optimizer.load_state_dict(previous_opt)
        return 0.0, 0.0


def training_state(device):
    torch.manual_seed(INIT_SEED)
    actor = GTOPolicyNetV7().to(device).eval()
    torch.manual_seed(INIT_SEED + 1)
    critic = PrivilegedCriticNetV7().to(device).eval()
    opt_a = torch.optim.AdamW(
        [{"params": m.parameters(), "lr_scale": 1.0} for m in actor.children()],
        lr=ACTOR_LR,
        betas=(0.70, 0.98),
        weight_decay=0.0,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=CRITIC_LR, weight_decay=0.0)
    return dict(
        actor=actor,
        critic=critic,
        anchor=deepcopy(actor),
        ema=deepcopy(critic),
        actor_opt=opt_a,
        critic_opt=opt_c,
    )


def reset_anchor(state, source):
    state["anchor"].load_state_dict(source.state_dict())
    info = reset_actor_momentum(state["actor_opt"])
    maximum = max(
        (float(s["exp_avg"].abs().max()) for s in state["actor_opt"].state.values()), default=0.0
    )
    if maximum != 0 or any(
        not torch.equal(a, b)
        for a, b in zip(state["anchor"].parameters(), source.parameters(), strict=True)
    ):
        raise AssertionError("Anchor synchronization failed")
    return info | {"max_exp_avg": maximum}


def save_checkpoint(folder, state, update):
    header = dict(schema=SCHEMA, menu_spec=V7_MENU.spec(), round=update)
    save_torch(folder / "current.pt", header | {"actor": state["actor"].state_dict()})
    save_torch(folder / "checkpoint.pt", header | {k: v.state_dict() for k, v in state.items()})


def restore_checkpoint(path, state, update, device):
    data = torch.load(path, map_location=device, weights_only=True)
    if (data["schema"], data["menu_spec"], data["round"]) != (SCHEMA, V7_MENU.spec(), update):
        raise ValueError(f"Incompatible training checkpoint {path}")
    for key, module in state.items():
        module.load_state_dict(data[key])


def fit_round(
    roots, state, update, device, *, rates=None, max_kl=MAX_KL, synthetic_facing=_overbet
):
    # Keep transformer dropout identical after a process restart or an A/B fork.
    torch.manual_seed(INIT_SEED + update)
    start = perf_counter()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    actor, critic = state["actor"], state["critic"]
    anchor, target = state["anchor"], state["ema"]
    if rates is None:
        scale = 0.5 if update > 200 else 1.0
        rates = (ACTOR_LR * scale, CRITIC_LR * scale)
    for key, rate in zip(("actor_opt", "critic_opt"), rates, strict=True):
        for group in state[key].param_groups:
            group["lr"] = rate
    if not all(p.requires_grad for p in actor.parameters()) or any(
        g["lr_scale"] != 1.0 for g in state["actor_opt"].param_groups
    ):
        raise AssertionError("Frozen policy parameters")
    before = {name: p.detach().clone() for name, p in actor.named_parameters()}
    nodes, natural, terminal = collect(
        roots, actor, V7_MENU, update, device, synthetic_facing=synthetic_facing
    )
    collect_end = perf_counter()
    audits = [
        branch(
            nodes[i : i + 96],
            actor,
            anchor,
            target,
            V7_MENU,
            99017 * update + i,
            repeats=REPEATS,
            mc=MC,
            device=device,
        )
        for i in range(0, len(nodes), 96)
    ]
    branch_end = perf_counter()
    tensors = _actor_critic_batches(nodes, V7_MENU, 7711 * update)
    strata = [
        dict(street=n.hand.street, live=int(n.features["seat_mask"].sum()), x=n.features)
        for n in nodes
    ]
    rng = np.random.default_rng(64390 * update)
    loss = fit_critic(critic, state["critic_opt"], tensors, terminal, device, rng, strata)
    update_target(target, critic, CRITIC_EMA)
    kl, fraction = fit_actor(
        actor,
        state["actor_opt"],
        anchor,
        target,
        tensors,
        torch.tensor([n.natural for n in nodes], dtype=torch.bool),
        device,
        rng,
        strata,
        max_kl,
    )
    with torch.no_grad():
        changes = {
            group: float(
                sum(
                    (p - before[name]).square().sum()
                    for name, p in actor.named_parameters()
                    if name.startswith(group + ".")
                ).sqrt()
            )
            for group in ("public", "open_head", "facing_head")
        }
    edges = max(a["max_river_exact_edges"] for a in audits)
    if edges > MAX_RIVER_EXACT_EDGES:
        raise AssertionError(f"Invalid river branch size: {edges} > {MAX_RIVER_EXACT_EDGES}")
    if not np.isfinite(loss):
        raise AssertionError(f"Non-finite critic loss: {loss}")
    if fraction and not all(v > 0 for v in changes.values()):
        raise AssertionError(f"Actor group failed to move: {changes}")
    metrics = dict(
        round=update,
        roots=len(roots),
        natural_nodes=len(natural),
        fit_nodes=len(nodes),
        synthetic_facing=sum(not n.natural for n in nodes),
        parameter_update_l2=changes,
        critic_loss=loss,
        actor_kl=kl,
        actor_step_fraction=fraction,
        warnings=[] if fraction else ["KL guard rejected actor update"],
        exact_depth_limit=EXACT_DEPTH,
        max_river_exact_edges=edges,
        river_sampled_decisions_beyond_limit=sum(
            a["river_sampled_decisions_beyond_limit"] for a in audits
        ),
        training_seconds=perf_counter() - start,
        collect_seconds=collect_end - start,
        branch_seconds=branch_end - collect_end,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(device)
        if torch.device(device).type == "cuda"
        else 0,
    )
    return natural, metrics


def verify_round(metrics):
    changes = list(metrics["parameter_update_l2"].values())
    fraction = metrics["actor_step_fraction"]
    if not np.isfinite([*changes, metrics["critic_loss"], metrics["actor_kl"], fraction]).all():
        raise ValueError("Non-finite training metrics")
    if metrics["bank"]["overlap"] != 0:
        raise ValueError("Training deck overlap")
    if fraction != 0 and min(changes) <= 0:
        raise ValueError("Frozen policy group on an accepted step")
    if fraction == 0 and any(changes):
        raise ValueError("Rejected actor step did not roll back")


def execute_round(
    roots, audit, state, update, device, folder, *, average_anchor=None, fit=fit_round
):
    from .average import record_natural

    natural, metrics = fit(roots, state, update, device)
    previous_file = folder.parent / f"u{update - 1:03}/training.json"
    previous = read_json(previous_file) if previous_file.is_file() else {}
    rejected = metrics["actor_step_fraction"] == 0
    streak = (
        (
            1
            + int(
                previous.get("consecutive_kl_rejections", previous.get("actor_step_fraction") == 0)
            )
        )
        if rejected
        else 0
    )
    metrics["consecutive_kl_rejections"] = streak
    metrics["bank"] = audit
    verify_round(metrics)
    if rejected:
        write_json(folder / "rejected.json", metrics)
        if streak >= 2:
            raise RuntimeError("Two consecutive actor KL rejections")
    else:
        (folder / "rejected.json").unlink(missing_ok=True)
    if update >= 101:
        metrics["reservoir"] = record_natural(folder.parent, update, natural)
    anchor_due = update % ANCHOR_PERIOD == 0 or previous.get("anchor_reset_deferred", False)
    metrics["anchor_reset_deferred"] = bool(anchor_due and rejected)
    if anchor_due and not rejected:
        source = average_anchor() if average_anchor is not None else state["actor"]
        metrics["anchor_reset"] = reset_anchor(state, source)
    save_checkpoint(folder, state, update)
    write_json(folder / "training.json", metrics)
    return metrics
