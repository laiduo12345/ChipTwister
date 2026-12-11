# Installation and training

Run these commands from the repository root with Python 3.13 and uv. Install the CPU build for inference and small training runs.

```sh
uv sync --locked --extra cpu
```

On Windows or Linux with a CUDA 13-compatible PyTorch setup, install the CUDA build with `uv sync --locked --extra cuda`. Use the same extra when running the commands below. Building `eval7` from source requires a C compiler for the selected Python installation.

## Runtime assets

Place the compatible frozen chart at `data/chiptwister/preflop.npz`. The chart can be taken from the original ChipTwister V7 inference bundle. Given the two original source files, `range_v2_blueprint.index.json` and `range_v2_preflop_policy.npy`, recreate it with the following command. The importer verifies both input hashes and the chart's suit symmetry.

```sh
uv run --extra cpu python -m pokermodel.shared.chart /path/to/frozen-chart-source
```

Place the pinned `preflop_equity.npz` at `artifacts/fullhouse/preflop_equity.npz`. The Fullhouse fallback also uses `deep_cfr_model.npz` in that directory. The original V7 inference bundle provides both files. The upstream fetcher downloads and verifies them by SHA-256.

```sh
uv run --extra cpu python -m pokermodel.fullhouse.artifacts
```

## Start and resume

This example uses a small CPU run. Change `--through` to continue in the same directory. Keep the other training inputs and root count fixed.

```sh
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 1 --workers 2 --roots-per-round 128
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 2 --workers 2 --roots-per-round 128
```

The default recipe generates 4,096 stratified roots for each update. For the standard 300-round base run, use a fresh directory and run the following command.

```sh
uv run --extra cuda chiptwister-train --run-dir runs/v7 --through 300 --device cuda --workers 8
```

Each round collects natural trajectories and synthetic facing-bet decisions, fits the privileged critic to branch and terminal outcomes, and updates the actor with regularized advantages. River branches expand exactly to depth two, subject to a 30-edge cap. Actor proposals are backtracked to satisfy a KL limit of 0.008. The anchor resets on every tenth round, with a missed reset deferred until the next accepted round. Learning rates are halved starting at u201. Natural replay is recorded from u101 with an 80-round window.

Training writes deck inventories under `banks/` and weights and metrics under `online/uNNN/`. For experiments with earlier datasets or held-out deals, pass their one-dimensional `int64` deck fingerprint arrays with repeatable `--prior-decks` flags on the initial invocation. The generator checks for collisions against those exclusions and all earlier training rounds in the run. A fresh run without the historical exclusions uses a local empty inventory and carries no historical overlap check against the original evaluation corpus.

To train with averaged anchors after u200, pass `--average-validation-bank PATH` from the start of the run. The file is JSON with a `records` list in the same format as `banks/train-uNNN.json`. Supply at least 256 distinct held-out, actionable flop roots. For each record, store the deck seed, starting stacks, preflop action pairs, flop player count, chart looseness, and an optional concatenated 52-card deck. These held-out deck fingerprints are automatically excluded from training. The anchor is fitted from natural replay and accepted only if mean total variation against the exact mixture is at most 0.025 on the supplied validation positions.

## V7.5 targeted fine-tuning

Start from a completed u300 training run. The fine-tuner reads the full u300 checkpoint, prior and round deck inventories, and the active natural replay window. It stores the continuation in a separate directory.

```sh
uv run --extra cuda chiptwister-finetune --base-run runs/v7 --run-dir runs/v7.5 --through 360 --device cuda --workers 8
```

The 4,096 roots per round include 2,782 standard samples, 576 six-seat two-way samples from three-bet or deeper lines, 492 deep two-way samples, and 246 extra four-way six-seat or two-way nine-seat samples. Synthetic facing-bet exposure increases from 25% to 35%, with extra emphasis on large bets. The actor and critic learning rates are 2.5e-5 and 1.0e-4, respectively, and the KL cap is 0.005. The optimizer state is restored from u300 and the actor anchor is synchronized at the fork.

The continuation automatically excludes the base run's prior and all 300 mainline round inventories. For the original evaluation protocol, pass the sealed window and scale-audit fingerprint arrays using `--prior-decks` on every invocation. The original evaluation used private held-out banks, external baseline policies, and separate audit jobs. The released CLI trains the policy and records the checkpoints.
