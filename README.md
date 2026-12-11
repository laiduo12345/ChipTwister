<div align="center">

<img src="docs/assets/banner.svg" alt="ChipTwister V7.5 — 9-Max No-Limit Hold'em Cash Game Policy" width="100%" />

<br />

<p>
  <strong>A compact, high-performance 9-Max No-Limit Texas Hold'em Cash Game policy &amp; self-play training engine.</strong><br />
  Supports 2–9 seats with a 1.80M-parameter neural postflop actor, frozen preflop blueprint chart, and 5.55 ms CPU p95 inference latency.
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Version-V7.5%20u360-0ea5e9?style=flat-square" alt="Version: V7.5 u360" />
  <img src="https://img.shields.io/badge/Game-9--Max%20NLHE%20Cash-f59e0b?style=flat-square" alt="Game: 9-Max NLHE Cash" />
  <img src="https://img.shields.io/badge/Python-3.13-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.13" />
  <img src="https://img.shields.io/badge/Actor-1.80M%20Params-8b5cf6?style=flat-square" alt="Actor: 1.80M Params" />
  <img src="https://img.shields.io/badge/CPU%20p95-5.55%20ms-14b8a6?style=flat-square" alt="CPU p95: 5.55 ms" />
</p>

<p>
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#-highlights">Highlights</a> •
  <a href="#-supported-scenarios">Scenarios</a> •
  <a href="#-where-it-excels">Strengths</a> •
  <a href="#-benchmarks--match-results">Benchmarks</a> •
  <a href="#-deployment-guide">Deployment</a> •
  <a href="#-training-guide">Training</a> •
  <a href="#-architecture--project-structure">Structure</a> •
  <a href="#-license--acknowledgments">License</a>
</p>

</div>

---

## ✨ Highlights

**ChipTwister V7.5 u360** is a **9-Max No-Limit Texas Hold'em Cash Game** policy built for real-time inference across **2 to 9 seats** under standard no-rake cash rules.

| 🎯 Game Format | 🧠 Compact Neural Actor | ⚡ Real-Time CPU Speed | 🏆 Verified Win Rates |
| :--- | :--- | :--- | :--- |
| **2–9 Max Cash Game**<br/>15–200 BB symmetric &amp; mixed stacks | **1,797,619 params** · compact-7slot-v7<br/>Dual-head FiLM + Transformer | **5.55 ms p95** per decision on CPU<br/>No GPU required for inference | Regular: **+12.59 to +14.80 BB/100**<br/>Stress: **+9.19 to +28.77 BB/100** |

- **Hybrid 3-Tier Policy Routing**: Frozen GTO blueprint chart preflop, native V7.5 neural actor for 2–4-way postflop pots, and automatic fallback for rare 5+-way postflop pots.
- **Targeted V7.5 Fine-Tuning**: Continues from V7 u300 for 60 rounds across 245,760 unique deals, strengthening deep-stack two-way pots, 3-bet/4-bet+ lines, and large overbet defense.

---

## 🃏 Supported Scenarios

ChipTwister V7.5 targets **standard no-rake NLHE Cash Games**.

### Table Formats & Stack Depths

| Dimension | Supported Coverage |
| :--- | :--- |
| **Table Sizes** | **2-Max Heads-Up**, **3–5-Max Short-Handed**, **6-Max**, and **7–9-Max Full Ring** |
| **Stack Depths** | Symmetric **25 / 50 / 100 / 200 BB** stacks, heavily weighted toward 100–200 BB, plus mixed **15–200 BB** stacks |
| **Streets** | Full-hand play across **Preflop, Flop, Turn, and River** |
| **V7.5 Postflop Menu** | 7 street-conditioned slots: Fold, Check/Call, 0.33P flop open, 0.5P, 1.0P, 1.5P turn/river open, and All-In below 4× pot |
| **Extensibility** | Optional search_hook override for real-time search and batch combo_policies evaluation |

### Decision Routing Policy

Policy selection is anchored to the **number of players seeing the flop**, keeping postflop strategy consistent even after later folds:

| Game State | Active Policy | Action Menu |
| :--- | :--- | :--- |
| **Preflop, 2–9 seats** | Frozen blueprint chart indexed by table family, position, effective BB stack, public history, and 169 hand classes | Chart-projected legal preflop sizes |
| **Postflop, 2–4 players at the flop** | **ChipTwister V7.5 Neural Actor** | 7-slot street-conditioned menu |
| **Postflop, 5+ players at the flop** | **Fullhouse Deep CFR Fallback** | 5-slot menu: Fold, Check/Call, 0.5P, 1.0P, All-In |

---

## 🎯 Where It Excels

Based on sealed match evaluations and V7.5's stratified training curriculum, ChipTwister V7.5 performs strongest in the following spots:

- **🔥 Deep-Stack, High-SPR Two-Way Cash Pots**: Strengthened across 100–200 BB two-way tables from Heads-Up to 9-Max, achieving **+129.85 BB/100** vs Metacap and **+70.56 BB/100** vs V6 u280 on the High-SPR two-way panel.
- **💥 3-Bet / 4-Bet+ Pots & Facing Large Overbets**: The dedicated **FiLM-modulated facing-bet head** and 35% synthetic overbet training exposure deliver **+28.77 BB/100** vs Metacap and **+14.97 BB/100** vs V6 u280 on the Stress suite.
- **🌐 All-Around 2–9 Seat Cash Play**: Statistically significant wins with Holm p = 0.0010 against every evaluated baseline on the 32-scenario Regular suite, plus **+5.13 BB/100** directly over V7 u300 across 51,200 hands.
- **⚡ Low-to-Mid SPR Commitment Decisions**: Strong pot-commitment and all-in geometry below SPR 4, scoring **+95.25 BB/100** vs Metacap on the Low-to-Mid SPR panel.
- **💻 Lightweight CPU Production Serving**: Runs at **5.55 ms p95** on CPU with 1.80M actor parameters, ideal for interactive play, game servers, and large-scale simulation.

---

## 📊 Benchmarks & Match Results

V7.5 u360 was evaluated on **sealed, zero-overlap deals** against four opponents:
1. **[Fullhouse](https://github.com/advitrocks9/fullhouse-bot)** — Deep CFR poker baseline
2. **Metacap** — External baseline policy
3. **ChipTwister V6 u280** — Previous-generation direct-pot-v6 neural policy
4. **ChipTwister V7 u300** — Pre-fine-tuning V7 mainline checkpoint

### Evaluation Protocol
- **Regular Suite**: **16,384 deals per opponent** across **32 scenarios** spanning 2–9 seats, played duplicate in both seat assignments.
- **Stress Suite**: **9,216 deals per opponent** across **24 fixed public lines**, played duplicate in both seat assignments.
- **Scale & Statistics**: **204,800 hands** per evaluation window; returns in **BB/100** where positive favors ChipTwister, with paired 95% confidence intervals and two-sided Holm-corrected p-values within each suite.

### Sealed Match Results

| Suite | Opponent | V7 u300 BB/100 [95% CI] | **V7.5 u360 BB/100 [95% CI]** | u360 Holm p |
| :--- | :--- | :---: | :---: | :---: |
| **Regular** | **Fullhouse** | +12.27 [7.43, 17.36] | **+12.71 [8.12, 17.34]** | 0.0010 ✅ |
| **Regular** | **Metacap** | +11.54 [7.48, 15.63] | **+12.59 [8.57, 16.46]** | 0.0010 ✅ |
| **Regular** | **V6 u280** | +10.95 [5.99, 16.00] | **+14.80 [9.85, 19.76]** | 0.0010 ✅ |
| **Regular · 51.2k direct** | **V7 u300** | — | **+5.13 [2.49, 7.80]** | Significant ✅ |
| **Stress** | **Fullhouse** | +8.79 [-0.59, 18.32] | **+9.19 [0.10, 17.99]** | 0.0913 ⚠️ |
| **Stress** | **Metacap** | +29.04 [19.16, 38.95] | **+28.77 [19.27, 38.45]** | 0.0010 ✅ |
| **Stress** | **V6 u280** | +15.74 [5.94, 25.75] | **+14.97 [4.88, 24.87]** | 0.0095 ✅ |

> [!TIP]
> On the Regular suite, V7.5 u360 defeats every opponent at p = 0.0010 and outperforms V7 u300 by **+5.13 BB/100**. On the Stress suite vs Fullhouse, the point estimate is +9.19 BB/100 with 95% CI [0.10, 17.99], remaining statistically inconclusive after Holm correction at p = 0.0913.

<details>
<summary>📈 <strong>Targeted Diagnostic Panels &amp; Audit Invariants</strong></summary>

<br />

Evaluated on **818 High-SPR two-way roots** and **256 Low-to-Mid SPR roots** with 3 shared random streams per root:

| u360 Panel | Opponent | BB/100 [95% cluster CI] |
| :--- | :--- | :---: |
| **High SPR, Two-Way** | Fullhouse | +43.26 [-18.58, 103.93] |
| **High SPR, Two-Way** | Metacap | **+129.85 [63.44, 198.31]** |
| **High SPR, Two-Way** | V6 u280 | **+70.56 [8.96, 133.09]** |
| **Low-to-Mid SPR** | Fullhouse | +93.96 [-17.61, 201.44] |
| **Low-to-Mid SPR** | Metacap | **+95.25 [10.16, 177.05]** |
| **Low-to-Mid SPR** | V6 u280 | +24.76 [-50.77, 97.01] |

</details>

---

## 🚀 Deployment Guide

### 1. Prerequisites
- **Python 3.13**
- **[uv](https://docs.astral.sh/uv/)** package manager
- A **C compiler** for building eval7 from source

### 2. Install Dependencies

Run from the repository root:

```bash
# CPU build for inference and lightweight local testing
uv sync --locked --extra cpu

# CUDA 13 build for Windows or Linux GPU inference and training
uv sync --locked --extra cuda
```

### 3. Provision Runtime Assets

Checkpoints and binary data assets are distributed outside Git via **GitHub Releases**. Place them in the following layout:

```text
ChipTwister/
├── model/
│   └── current.pt                       # V7.5 u360 actor checkpoint
├── data/chiptwister/
│   └── preflop.npz                      # Frozen preflop blueprint chart
└── artifacts/fullhouse/
    ├── preflop_equity.npz               # Pinned preflop equity lookup table
    └── deep_cfr_model.npz               # Fullhouse 5+-way fallback weights
```

1. **Model Checkpoint**: Download and extract the V7.5 u360 actor file from GitHub Releases to model/current.pt.
2. **Preflop Chart**: Copy preflop.npz from the inference release bundle to data/chiptwister/preflop.npz, or rebuild and SHA-256 verify it from range_v2_blueprint.index.json and range_v2_preflop_policy.npy:
   ```bash
   uv run --extra cpu python -m pokermodel.shared.chart /path/to/frozen-chart-source
   ```
3. **Fullhouse Equity & Fallback Weights**: Download and SHA-256 verify both files automatically:
   ```bash
   uv run --extra cpu python -m pokermodel.fullhouse.artifacts
   ```

### 4. Quick-Start Inference

```python
from pokermodel.shared.game import TreeHand
from pokermodel.chiptwister_v7.router import V7Router

# Load the 1.80M-parameter V7.5 actor on CPU (or device="cuda")
policy = V7Router.load("model/current.pt", device="cpu")

# Create a 100 BB cash hand (supports 2–9 seats)
hand = TreeHand({0: 1000, 1: 1000}, button=0, seed=7, sb=5, bb=10)
hand.play("CALL", 10)
hand.play("CHECK", 10)

# Query legal action probabilities, routing source, and latency
actions, probabilities, info = policy.decide_distribution(hand)
print(f"Route: {info['source']} | Latency: {info['ms']:.2f} ms")
for (kind, target), prob in zip(actions, probabilities, strict=True):
    print(f"  {kind:<6} target={target:<4} p={float(prob):.4f}")
```

<details>
<summary>🔧 <strong>9-Max Example, Action Sampling &amp; Legacy V6 Usage</strong></summary>

<br />

**9-Max Cash Table & Deterministic Sampling**:
```python
# 9-seat 100 BB cash table
stacks = {seat: 1000 for seat in range(9)}
hand = TreeHand(stacks, button=0, seed=42, sb=5, bb=10)

# Sample and apply an action using a deterministic random stream index
policy.act(hand, index=0)
```

**Loading Legacy V6 Checkpoints**:
```python
from pokermodel.chiptwister_v6.router import V6Router

v6_policy = V6Router.load("model/v6_u280.pt", device="cpu")
actions, probs = v6_policy.distribution(hand)
```

</details>

---

## 🏋️ Training Guide

ChipTwister V7.5 is trained in two reproducible stages using self-play with a privileged critic, depth-2 river branch rollouts, and KL-regularized policy updates.

> [!IMPORTANT]
> Provision both data/chiptwister/preflop.npz and artifacts/fullhouse/preflop_equity.npz before starting training.

### Quick Local Smoke Test

Run a small CPU test and verify resumable checkpointing while keeping root count and assets fixed:

```bash
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 1 --workers 2 --roots-per-round 128
uv run --extra cpu chiptwister-train --run-dir runs/local-v7 --through 2 --workers 2 --roots-per-round 128
```

### Stage 1: V7 Base Self-Play · u001 to u300

Generates **4,096 stratified roots per round** across 2–9 seats and 2–4 flop players, with KL backtracking cap 0.008, anchor resets every 10 rounds, LR halving at u201, and an 80-round natural replay window starting at u101:

```bash
uv run --extra cuda chiptwister-train \
  --run-dir runs/v7 \
  --through 300 \
  --device cuda \
  --workers 8
```

- Pass repeatable --prior-decks flags pointing to int64 deck fingerprint arrays to enforce zero physical deck overlap with held-out evaluation banks.
- Pass --average-validation-bank with at least 256 distinct held-out flop roots from round 1 to enable mixture-averaged anchors after u200.

### Stage 2: V7.5 Targeted Fine-Tuning · u301 to u360

Forks from a completed u300 run into an isolated directory and automatically excludes all prior and mainline decks:

```bash
uv run --extra cuda chiptwister-finetune \
  --base-run runs/v7 \
  --run-dir runs/v7.5 \
  --through 360 \
  --device cuda \
  --workers 8
```

| V7.5 Fine-Tuning Recipe | Configuration |
| :--- | :--- |
| **Root Stratification** | 4,096 roots/round: 2,782 base + 576 6-max 3-bet/4-bet+ two-way + 492 200 BB deep two-way + 246 6-max 4-way &amp; 9-max two-way |
| **Synthetic Facing-Bet Exposure** | Increased from 25% to 35%, emphasizing 0.75P–2.0P large bets and overbets |
| **Optimization & Trust Region** | Actor LR 2.5e-5, Critic LR 1.0e-4, tightened KL cap 0.005 |

Each round writes deck inventories under banks/ and weights plus receipts under online/uNNN/, including current.pt for inference, checkpoint.pt for full resume, and training.json for audited metrics. See [docs/training.md](docs/training.md) for full details.

---

## 🏗️ Architecture & Project Structure

### Hybrid Policy & Neural Actor Overview

```mermaid
flowchart LR
    State["🃏 Game State<br/>2–9 Max Cash"] --> Router{"V7Router"}
    Router -->|"Preflop"| Chart["📘 Frozen Blueprint Chart<br/>169 Hand Classes"]
    Router -->|"Postflop: 5+ at Flop"| FH["🏛️ Fullhouse Fallback<br/>5-Slot Deep CFR"]
    Router -->|"Postflop: 2–4 at Flop"| Enc["🧠 V7.5 Encoders<br/>Cards CNN · History TF · Seats TF<br/>+ Public · Actions · Structure"]
    Enc --> Shared["Shared Trunk<br/>384-d LayerNorm + SiLU"]
    Shared -->|"Facing Bet"| FiLM["🎛️ FiLM Facing-Bet Head<br/>11-d Context → Scale/Shift + 2×ResBlock"]
    Shared -->|"Unopened / Checked To"| Open["⚡ Open Head<br/>2×ResBlock"]
    FiLM --> Softmax["Masked Softmax → 7 Action Slots"]
    Open --> Softmax
```

| Component | Parameters / Width | Key Design |
| :--- | :--- | :--- |
| **Cards Encoder** | 6×4×13 → 128-d | Local 24ch conv + separate 32ch suit and rank convolutions with suit canonicalization |
| **History Encoder** | T×8 → 128-d | 2-layer, 4-head width-64 Transformer + per-street last event, attention pooling, and 20 summary features |
| **Seats Encoder** | 4×21 → 192-d | 2-layer, 4-head width-96 Transformer over live seats with chart-derived range features |
| **Dual Policy Heads** | **1,797,619 total** | Shared 384-d trunk feeding separate **Open** and **FiLM Facing-Bet** residual heads into 7 action logits |
| **Privileged Critic** | **1,846,958 total** | Training-only critic observing true private hole cards; outputs chip-conserving per-seat EV, 7 Q-values, and advantages |

For exact tensor shapes, FiLM equations, and action-slot legality rules, read [docs/model.md](docs/model.md).

### Repository Structure

```text
ChipTwister/
├── docs/
│   ├── assets/banner.svg              # Repository hero artwork
│   ├── model.md                       # V7.5 architecture, inputs, critic & action slots
│   ├── training.md                    # Asset setup, base self-play & fine-tuning guide
│   └── evaluation.md                  # Sealed match tables, panels & invariant audit
├── src/pokermodel/
│   ├── chiptwister_v7/                # V7 / V7.5 actor, critic, V7Router & training CLIs
│   │   ├── nets.py                    # compact-7slot-v7 neural actor & privileged critic
│   │   ├── router.py                  # V7Router for chart, neural & Fullhouse routing
│   │   ├── actions.py                 # 7-slot street-conditioned action menu
│   │   ├── banks.py                   # Stratified 2–9 seat root sampler & deck fingerprints
│   │   ├── branch.py                  # Depth-2 river expansion & critic rollouts
│   │   ├── trainer.py                 # Regularized actor-critic updates & KL backtracking
│   │   ├── pipeline.py                # chiptwister-train CLI entry point
│   │   └── finetune.py                # chiptwister-finetune CLI entry point
│   ├── chiptwister_v6/                # Legacy V6 actor & V6Router
│   ├── shared/                        # Version-agnostic TreeHand, encoders, range & chart
│   ├── fullhouse/                     # Fullhouse Deep CFR fallback & artifact fetcher
│   ├── training/                      # Atomic checkpointing & run-directory locking
│   ├── simulation.py                  # Authoritative 2–9 seat NLHE state machine
│   ├── rules.py                       # Card indexing, legal bounds & history validation
│   └── contracts.py / constants.py    # Public no-rake NLHE ruleset & schemas
├── pyproject.toml                     # Python 3.13 + uv / Hatchling package config
├── uv.lock                            # Locked CPU & CUDA 13 dependency graph
└── LICENSE                            # MIT License
```

---

## 📚 Documentation

- **[Model Architecture](docs/model.md)** — Detailed tensor specifications, encoder layers, FiLM modulation, action-slot rules, and privileged critic formulation.
- **[Installation & Training](docs/training.md)** — Environment setup, SHA-256 verified asset import, base self-play, and V7.5 fine-tuning.
- **[Evaluation Report](docs/evaluation.md)** — Full sealed match tables, confidence intervals, targeted SPR panels, and invariant checks.

---

## 📄 License & Acknowledgments

This project is released under the **[MIT License](LICENSE)**.

- **Third-Party Notice**: Files under src/pokermodel/fullhouse/upstream/ are adapted from [advitrocks9/fullhouse-bot](https://github.com/advitrocks9/fullhouse-bot) under its original [MIT License](src/pokermodel/fullhouse/upstream/LICENSE); see [NOTICE.md](src/pokermodel/fullhouse/upstream/NOTICE.md) for details.
