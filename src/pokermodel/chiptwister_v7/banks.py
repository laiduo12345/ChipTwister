"""Sealed, stratified 2–4-way roots from frozen chart play."""

import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from pokermodel.rules import CARD_INDEX, DECK
from pokermodel.shared.bank_io import (
    FAMILY,
    KINDS,
    apportion,
    atomic_json,
    deck_fingerprint,
    digest,
    read_json,
    save_array,
)
from pokermodel.shared.conditional_deals import _enumerate
from pokermodel.shared.game import COMBOS, TreeHand, hand_class
from pokermodel.shared.preflop_context import (
    TABLE,
    chart_actions,
    preflop_line,
    public_action,
)
from pokermodel.training.checkpoint import run_lock

from . import RUN, SCHEMA
from .replay import _checked_restore, effective_spr

DEPTHS_V7 = (25, 50, 100, 100, 200, 200)
BANK = RUN / "banks"
COUNT = 4096


def inventory(folder, prior_decks=(), held_out=()):
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder):
        index = folder / "inventory.json"
        prior = folder / "prior.npy"
        if index.exists():
            meta = read_json(index)
            if digest(prior) != meta["sha256"]:
                raise ValueError("Corrupt V7 prior")
            return meta
        sources = {}
        inputs = [np.asarray(held_out, dtype=np.int64)]
        for path in prior_decks:
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if values.ndim != 1 or values.dtype != np.dtype("int64"):
                raise ValueError(f"Expected a one-dimensional int64 fingerprint array: {path}")
            inputs.append(values)
            sources[str(path)] = digest(path)
        merged = np.unique(np.concatenate(inputs))
        save_array(prior, merged)
        meta = dict(schema=SCHEMA, sources=sources, sha256=digest(prior), unique=len(merged))
        atomic_json(index, meta)
        return meta


def layout(update, count):
    rng = random.Random(f"v7-layout/{update}/{count}")
    families = apportion(count, (20, 15, 50, 15))
    k2, k3, k4 = map(int, apportion(count, (78, 15, 7)))
    loose4 = round(0.70 * k4)
    rare = k4 - loose4
    # Preserve layout-v1 RNG offsets for the sealed u001/u002 sequence.
    rng.randint(7, 9)
    rows = []
    rows.extend((rng.randint(7, 9), 4, 0.0) for _ in range(rare))
    families[3] -= rare
    for k, size, nloose, looseness in (
        (2, k2, int(0.08 * k2), 0.15),
        (3, k3, round(k3 * 0.25), 0.20),
        (4, loose4, loose4, 0.25),
    ):
        hu = int(families[0]) if k == 2 else 0
        alloc = apportion(size - hu, families[1:]) if size > hu else [0, 0, 0]
        tables = [2] * hu
        for group, number in enumerate(alloc, 1):
            tables.extend(rng.choice([n for n in FAMILY[group] if n >= k]) for _ in range(number))
        families[0] -= hu
        families[1:] -= alloc
        rng.shuffle(tables)
        rows.extend((n, k, looseness if i < nloose else 0.0) for i, n in enumerate(tables))
    pure = [i for i, (_, k, loose) in enumerate(rows) if k == 2 and loose == 0]
    four = set(rng.sample([i for i in pure if rows[i][0] >= 4], round(len(pure) * 0.08)))
    three = set(rng.sample([i for i in pure if i not in four], round(len(pure) * 0.20)))
    mixed = set(
        rng.sample(
            [i for i, (n, k, loose) in enumerate(rows) if loose or (k != 4 and n != k) or k == 2],
            round(count * 0.2),
        )
    )
    rng.shuffle(pure)  # Reserved permutation in the sealed layout-v1 sequence.
    jobs = [
        (
            n,
            k,
            loose,
            3 if i in four else 2 if i in three else 0 if k == 2 and not loose else -1,
            i in mixed,
        )
        for i, (n, k, loose) in enumerate(rows)
    ]
    rng.shuffle(jobs)
    return jobs


@lru_cache(maxsize=32)
def _rare_lines(stacks, k):
    return _enumerate(stacks, k)


def _rare_record(rng, stacks, k):
    lines = _rare_lines(tuple(stacks), k)
    if not lines:
        return None
    masses = [v[1] for v in lines]
    for _ in range(10000):
        line, _, distributions = rng.choices(lines, weights=masses)[0]
        holes = COMBOS[[rng.choices(range(len(COMBOS)), cum_weights=d)[0] for d in distributions]]
        used = set(holes.ravel().tolist())
        if len(used) != 2 * len(stacks):
            continue
        for pair in holes:
            if rng.getrandbits(1):
                pair[:] = pair[::-1]
        tail = [i for i in range(52) if i not in used]
        rng.shuffle(tail)
        deck = [DECK[i] for i in [*np.roll(holes, -1, axis=0).T.ravel(), *tail]]
        return [
            deck_fingerprint(deck),
            stacks,
            [[KINDS.index(a), t] for a, t in line],
            k,
            0.0,
            "".join(deck),
        ]
    raise ValueError("Rare chart sampler exhausted")


def _sample(job, *, depths=DEPTHS_V7, mixed_range=(15, 200)):
    update, index, spec = job
    n, k, loose, required, mixed = spec
    rng = random.Random(f"compact-7slot-v7/roots/{update}/{index}")
    for _ in range(200):
        stack_depths = depths[1:] if required == 3 else depths
        stacks = (
            [rng.randint(*mixed_range) * 10 for _ in range(n)]
            if mixed
            else [rng.choice(stack_depths) * 10] * n
        )
        if mixed and len(set(stacks)) == 1:
            continue
        if not loose and (k == 4 or k == n == 3):
            record = _rare_record(rng, stacks, k)
            if record:
                return record
            continue
        # Conditional rejection on actual chart hands. Cache public move probabilities
        # within each stack vector, including the correct per-class conditional law.
        cache = {}
        for _ in range(1500):
            hand = TreeHand(dict(enumerate(stacks)), 0, rng.getrandbits(63), sb=5, bb=10)
            line = ()
            while not hand.terminal and hand.street == 0:
                if line not in cache:
                    options = chart_actions(hand, line, loose)
                    cache[line] = tuple(options), np.cumsum(list(options.values()), axis=0)
                moves, cumul = cache[line]
                seat = hand.actor
                a, b = hand.players[seat].hole
                column = cumul[:, hand_class(CARD_INDEX[a], CARD_INDEX[b])]
                move = moves[
                    column.searchsorted(rng.random() * float(column[-1]), side="right").clip(
                        0, len(moves) - 1
                    )
                ]
                hand.play(*move)
                line += (public_action(seat, *move, hand.bb),)
            if (
                hand.terminal
                or hand.street != 1
                or sum(not p.folded for p in hand.players.values()) != k
            ):
                continue
            actions = preflop_line(hand)
            raises = sum(kind == "RAISE" for _, kind, _ in actions)
            if (
                required == 3
                and raises < 3
                or required == 2
                and raises != 2
                or required == 0
                and raises > 1
            ):
                continue
            return [hand.seed, stacks, [[KINDS.index(a), t] for _, a, t in actions], k, loose]
    raise RuntimeError(f"No eligible root for {job}")


def make_round(
    update, *, folder=BANK, workers=4, count=COUNT, specs=None, sampler=_sample, describe=None
):
    prior = inventory(folder)
    path = folder / f"train-u{update:03}.json"
    decks = path.with_suffix(".decks.npy")
    specs = layout(update, count) if specs is None else specs
    if path.exists():
        data = read_json(path)
        records = data["records"]
        if len(records) != count or digest(decks) != data["physical_sha256"]:
            raise ValueError(f"Corrupt round {path}")
    else:
        jobs = [(update, i, spec) for i, spec in enumerate(specs)]
        if workers == 1:
            records = list(map(sampler, jobs))
        else:
            with ProcessPoolExecutor(workers) as pool:
                records = list(pool.map(sampler, jobs, chunksize=8))
    roots = [_checked_restore(r) for r in records]
    prints = np.array([deck_fingerprint(h.deck) for h in roots], np.int64)
    ks = np.array([len(h.root_active) for h in roots])
    spr = np.array([effective_spr(h) for h in roots])
    deep = float((spr[ks == 2] >= 6).mean())
    low = float((spr < 6).mean())
    if deep < 0.50 or low < 0.20 or len(np.unique(prints)) != count:
        raise ValueError(f"Failed root quotas or physical uniqueness {deep=} {low=}")
    with run_lock(folder):
        known = np.load(folder / "prior.npy", mmap_mode="r")
        others = (p for p in folder.glob("train-*.decks.npy") if p != decks)
        indices = known.searchsorted(prints)
        hits = indices < len(known)
        if np.any(known[indices[hits]] == prints[hits]) or any(
            np.intersect1d(prints, np.load(p)).size for p in others
        ):
            raise ValueError("Overlapping physical decks")
        if path.exists() and not np.array_equal(prints, np.load(decks)):
            raise ValueError("Recorded hands do not reproduce the physical fingerprint inventory")
        if not path.exists():
            save_array(decks, prints)
        audit = dict(
            schema=SCHEMA,
            round=update,
            count=count,
            table_sha256=digest(TABLE),
            physical_sha256=digest(decks),
            prior_sha256=prior["sha256"],
            overlap=0,
            k_counts=dict(Counter(map(str, ks))),
            deep_spr_fraction_k2=deep,
            low_mid_spr_fraction=low,
        )
        if describe is not None:
            audit |= describe(specs, records)
        if path.exists() and read_json(path) != audit | {"records": records}:
            raise ValueError("Round receipt differs from replay")
        if not path.exists():
            atomic_json(path, audit | {"records": records})
    return roots, audit
