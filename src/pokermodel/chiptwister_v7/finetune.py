"""Continue a V7 u300 run with the V7.5 targeted self-play recipe."""

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2

from pokermodel.shared.bank_io import KINDS, read_json, write_json
from pokermodel.shared.game import bounds
from pokermodel.training.checkpoint import run_lock

from . import average, banks, trainer
from .pipeline import EQUITY, add_options, initialize_runtime, parse_device
from .replay import effective_spr

RATES = (2.5e-5, 1e-4)
MAX_KL = 0.005
QUOTAS = {"base": 2782, "a": 576, "b": 492, "c": 246}


@dataclass(frozen=True)
class RootSpec:
    group: str
    job: tuple
    depths: tuple | None = None
    short_mixed: bool = False
    single_raise: bool = False


def layout(update):
    result = [RootSpec("base", job) for job in banks.layout(update, QUOTAS["base"])]
    result += [
        RootSpec("a", (6, 2, 0.0, required, False), depths)
        for required, depths in ((3, (50, 50, 100, 200)), (2, (100, 200)))
        for _ in range(288)
    ]
    for n, count, single_raised in ((2, 246, 172), (6, 148, 104), (3, 98, 68)):
        result += [
            RootSpec(
                "b",
                (n, 2, 0.0, 0 if i < single_raised else 2, False),
                (200,),
                single_raise=i < single_raised,
            )
            for i in range(count)
        ]
    result += [
        RootSpec("c", (6, 4, 0.25, -1, i >= 82), (25, 50), short_mixed=i >= 82) for i in range(123)
    ]
    result += [
        RootSpec("c", (9, 2, 0.0, 0 if i < 86 else 2, False), (100, 200), single_raise=i < 86)
        for i in range(123)
    ]
    random.Random(f"v7.5-layout/{update}").shuffle(result)
    return result


def sample(task):
    update, index, spec = task
    if spec.group == "base":
        return banks._sample((update, index, spec.job))
    mixed_range = (25, 100) if spec.short_mixed else (15, 200)
    for retry in range(50):
        record = banks._sample(
            (update, index + retry * banks.COUNT, spec.job),
            depths=spec.depths,
            mixed_range=mixed_range,
        )
        if not spec.single_raise or raise_count(record[2]) == 1:
            return record
    raise RuntimeError(f"No single-raised chart root for u{update} index {index}")


def raise_count(line):
    return sum(KINDS[kind] == "RAISE" for kind, _ in line)


def describe_bank(specs, records):
    counts = dict.fromkeys(QUOTAS, 0)
    for spec, record in zip(specs, records, strict=True):
        n, k, loose, required, mixed = spec.job
        _, stacks, line, live, looseness, *_ = record
        if (len(stacks), live, looseness) != (n, k, loose):
            raise ValueError("Chart root differs from its stratum")
        counts[spec.group] += 1
        if spec.group == "base":
            continue
        if mixed:
            valid = len(set(stacks)) > 1 and all(250 <= x <= 1000 for x in stacks)
        else:
            valid = len(set(stacks)) == 1 and stacks[0] / 10 in spec.depths
        raises = raise_count(line)
        if (
            not valid
            or (required == 3 and raises < 3)
            or (required == 2 and raises != 2)
            or (spec.single_raise and raises != 1)
        ):
            raise ValueError("Target chart exposure differs from its specification")
    if counts != QUOTAS:
        raise ValueError(f"Incorrect fine-tuning root quotas: {counts}")
    return {"strata": counts}


def overbet(trace, update):
    rng = random.Random(f"overbet-v7/{update}/{trace[0].hand.seed}")
    if rng.random() >= 0.35:
        return None
    choices = [row.hand for row in trace if bounds(row.hand)[0] == 0]
    rng.shuffle(choices)
    for hand in choices:
        facing = hand.fork()
        pot = sum(p.total for p in facing.players.values())
        _, top, aggressive = bounds(facing)
        if facing.street == 1:
            ratios = (0.33, 0.75, 1.0, 1.5)
            if effective_spr(facing) >= 6:
                ratios += (1.5,)
        else:
            ratios = (0.75, 1.0, 1.5, 1.5, 2.0)
        wager = facing.players[facing.actor].street + round(pot * rng.choice(ratios))
        if aggressive and max(facing.bb, facing.min_raise) <= wager < top:
            facing.play("RAISE" if facing.current_bet else "BET", wager)
            if not facing.terminal and bounds(facing)[0]:
                return facing
    return None


def fit(roots, state, update, device):
    natural, metrics = trainer.fit_round(
        roots, state, update, device, rates=RATES, max_kl=MAX_KL, synthetic_facing=overbet
    )
    if metrics["actor_kl"] > MAX_KL:
        raise ValueError("Fine-tuning KL exceeds its limit")
    return natural, metrics | {"learning_rates": dict(zip(("actor", "critic"), RATES, strict=True))}


def base_inventory(base):
    bank_dir = base / "banks"
    prior = bank_dir / "prior.npy"
    if banks.digest(prior) != read_json(bank_dir / "inventory.json")["sha256"]:
        raise ValueError("Base deck exclusions differ from their inventory")
    inputs = [prior]
    for update in range(1, 301):
        path = bank_dir / f"train-u{update:03}.decks.npy"
        receipt = read_json(base / f"online/u{update:03}/training.json")
        if banks.digest(path) != receipt["bank"]["physical_sha256"]:
            raise ValueError(f"Base training deck receipt differs at u{update:03}")
        inputs.append(path)
    return inputs


def copy_history(base_online, online, latest):
    first = max(221, latest - average.WINDOW + 1)
    files = [average.shard_path(base_online, u) for u in range(first, 301)]
    files.extend(base_online / f"u{u:03}/current.pt" for u in range(first - 1, 301))
    for source in files:
        target = online / source.relative_to(base_online)
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.hardlink_to(source)
        except OSError:
            temporary = target.with_suffix(".tmp")
            copy2(source, temporary)
            temporary.replace(target)


def run(args, device):
    initialize_runtime(args.threads)
    base = args.base_run.resolve()
    run_dir = args.run_dir.resolve()
    if base == run_dir:
        raise ValueError("Choose a separate fine-tuning run directory")
    base_checkpoint = base / "online/u300/checkpoint.pt"
    sources = base_inventory(base) + [path.resolve() for path in args.prior_decks]
    chart_sha256 = banks.digest(banks.TABLE)
    if chart_sha256 != read_json(base / "online/u300/training.json")["bank"]["table_sha256"]:
        raise ValueError("The frozen chart differs from the base run")
    setup = {
        "recipe": "v7.5",
        "checkpoint_sha256": banks.digest(base_checkpoint),
        "chart_sha256": chart_sha256,
        "equity_sha256": banks.digest(EQUITY),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    online = run_dir / "online"
    bank_dir = run_dir / "banks"
    with run_lock(run_dir):
        setup_path = run_dir / "run.json"
        if setup_path.exists() and read_json(setup_path) != setup:
            raise ValueError("Fine-tuning inputs changed")
        prior = banks.inventory(bank_dir, sources)
        if prior["sources"] != {str(path): banks.digest(path) for path in sources}:
            raise ValueError("Fine-tuning deck exclusions changed")
        if not setup_path.exists():
            write_json(setup_path, setup)

        state = trainer.training_state(device)
        latest = 300
        for update in range(301, args.through + 1):
            path = online / f"u{update:03}/training.json"
            if not path.exists():
                break
            metrics = read_json(path)
            trainer.verify_round(metrics)
            if (
                metrics["round"] != update
                or metrics["actor_kl"] > MAX_KL
                or metrics["bank"]["strata"] != QUOTAS
            ):
                raise ValueError(f"Invalid fine-tuning receipt at u{update:03}")
            latest = update
        if latest == 300:
            trainer.restore_checkpoint(base_checkpoint, state, 300, device)
            trainer.reset_anchor(state, state["actor"])
        else:
            trainer.restore_checkpoint(
                online / f"u{latest:03}/checkpoint.pt", state, latest, device
            )

        if latest == args.through:
            print(f"Already complete through u{latest:03}", flush=True)
            return
        copy_history(base / "online", online, latest)

        for update in range(latest + 1, args.through + 1):
            roots, audit = banks.make_round(
                update,
                folder=bank_dir,
                workers=args.workers,
                specs=layout(update),
                sampler=sample,
                describe=describe_bank,
            )
            metrics = trainer.execute_round(
                roots, audit, state, update, device, online / f"u{update:03}", fit=fit
            )
            print(
                f"u{update:03}: {metrics['roots']} roots, "
                f"critic loss {metrics['critic_loss']:.6f}, "
                f"actor KL {metrics['actor_kl']:.6f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, workers=8)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--prior-decks", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not 301 <= args.through <= 360:
        parser.error("--through must be in 301..360")
    run(args, parse_device(parser, args))


if __name__ == "__main__":
    main()
