"""Train or resume the V7 mainline in an isolated run directory."""

import argparse
from pathlib import Path

import torch

from pokermodel.shared.bank_io import deck_fingerprint, digest, read_json, write_json
from pokermodel.shared.observations import equity_table
from pokermodel.shared.preflop_context import TABLE, tables
from pokermodel.training.checkpoint import run_lock

from .average import fit_average
from .banks import COUNT, inventory, make_round
from .replay import _checked_restore, probe_positions
from .trainer import (
    execute_round,
    restore_checkpoint,
    save_checkpoint,
    training_state,
    verify_round,
)

EQUITY = Path("artifacts/fullhouse/preflop_equity.npz")


def validation_set(path):
    if path is None:
        return [], ()
    roots = [_checked_restore(record) for record in read_json(path)["records"]]
    prints = tuple(deck_fingerprint(hand.deck) for hand in roots)
    if len(roots) < 256 or len(set(prints)) != len(roots):
        raise ValueError("Average-anchor validation requires at least 256 distinct held-out roots")
    return [node for root in roots for node in probe_positions(root)], prints


def initialize_runtime(threads):
    for path in (TABLE, EQUITY):
        if not path.is_file():
            raise FileNotFoundError(f"Missing runtime asset {path}; see docs/training.md")
    tables()
    equity_table()
    torch.set_num_threads(threads)


def train(run_dir, end, device, workers, threads, count, prior_decks, validation_bank):
    initialize_runtime(threads)
    run_dir.mkdir(parents=True, exist_ok=True)
    online = run_dir / "online"
    banks = run_dir / "banks"
    with run_lock(run_dir):
        setup_path = run_dir / "run.json"
        validation_sha = digest(validation_bank) if validation_bank else None
        setup = {
            "roots_per_round": count,
            "chart_sha256": digest(TABLE),
            "equity_sha256": digest(EQUITY),
            "average_validation_sha256": validation_sha,
        }
        if setup_path.exists():
            if read_json(setup_path) != setup:
                raise ValueError("Run assets or training settings changed")
            if prior_decks:
                sources = {str(path): digest(path) for path in prior_decks}
                if read_json(banks / "inventory.json")["sources"] != sources:
                    raise ValueError("Run deck exclusions changed")

        hands, held_out = validation_set(validation_bank)
        inventory(banks, prior_decks, held_out)
        if not setup_path.exists():
            write_json(setup_path, setup)

        state = training_state(device)
        latest = 0
        for update in range(1, end + 1):
            record = online / f"u{update:03}/training.json"
            if not record.is_file():
                break
            verify_round(read_json(record))
            latest = update
        checkpoint = online / f"u{latest:03}/checkpoint.pt"
        if latest or checkpoint.is_file():
            restore_checkpoint(checkpoint, state, latest, device)
        else:
            save_checkpoint(checkpoint.parent, state, 0)
        if latest == end:
            print(f"Already complete through u{end:03}", flush=True)
            return

        for update in range(latest + 1, end + 1):
            roots, audit = make_round(update, folder=banks, workers=workers, count=count)
            average_anchor = None
            if hands and update >= 201:

                def average_anchor(update=update):
                    return fit_average(online, update, state["actor"], device, hands=hands)[0]

            metrics = execute_round(
                roots,
                audit,
                state,
                update,
                device,
                online / f"u{update:03}",
                average_anchor=average_anchor,
            )
            print(
                f"u{update:03}: {metrics['roots']} roots, "
                f"critic loss {metrics['critic_loss']:.6f}, "
                f"actor KL {metrics['actor_kl']:.6f}, "
                f"actor step {metrics['actor_step_fraction']:.4f}",
                flush=True,
            )


def add_options(parser, *, workers):
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--through", required=True, type=int, metavar="ROUND")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<index>")
    parser.add_argument("--workers", type=int, default=workers, help="Root generation processes")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")


def parse_device(parser, args):
    if args.workers < 1 or args.threads < 1:
        parser.error("Workers and threads must be positive")
    try:
        device = torch.device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    if device.type not in ("cpu", "cuda"):
        parser.error("--device requires cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the current PyTorch environment")
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser, workers=4)
    parser.add_argument("--roots-per-round", type=int, default=COUNT)
    parser.add_argument("--prior-decks", type=Path, action="append", default=[])
    parser.add_argument("--average-validation-bank", type=Path)
    args = parser.parse_args()
    if not 1 <= args.through <= 300:
        parser.error("--through must be in 1..300")
    if args.roots_per_round < 64:
        parser.error("A round requires at least 64 roots")
    device = parse_device(parser, args)
    train(
        args.run_dir,
        args.through,
        device,
        args.workers,
        args.threads,
        args.roots_per_round,
        args.prior_decks,
        args.average_validation_bank,
    )


if __name__ == "__main__":
    main()
