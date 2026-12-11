# ChipTwister V7.5 architecture

V7.5 u360 uses the `compact-7slot-v7` architecture. V7.5 is the result of targeted fine-tuning of V7 u300. Both use the same network shapes, feature definitions, action slots, and checkpoint format.

## Routing

| Game state | Policy |
| --- | --- |
| Preflop | Frozen chart indexed by public betting history, seat position, effective stack, and the acting player's starting-hand class |
| Flop, turn, or river with 2–4 players at the flop | V7.5 neural actor |
| Flop, turn, or river with 5 or more players at the flop | Fullhouse fallback using its own five-action menu |

The router counts players at the flop to keep policy selection consistent after later folds. The neural actor observes the acting player's hole cards, the public board, betting history, and stack state. Range features estimate the other players' holdings from the preflop chart and known cards. The critic receives the simulator's actual private holdings during training.

## Actor inputs

The tables omit the batch dimension. `T` is the longest recorded history in the batch.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `cards` | `6 × 4 × 13` | Binary planes for the acting player's hole cards, flop, turn, river, the full board, and all visible cards. The encoder orders suit rows by the visible card signatures. |
| `events`, `event_mask` | `T × 8`, `T` | Chronological events with kind, street, actor-relative seat, and five numeric features for sizing, remaining stack, and whether the action belongs to the acting player. The mask identifies actual events. |
| `structure` | `26` | Twenty history summary features, including street-level aggression and pot size, followed by six features for the number of players able to act, all-in status, stack-to-pot ratio, and position. |
| `seats`, `seat_mask` | `4 × 21`, `4` | Live seats in actor-relative order, with the acting player first. Each seat has 13 public state features and eight chart-derived range features. |
| `public` | `73` | The 51-feature public card and game-state vector, 14 range comparison features, a four-way preflop raise-count indicator, and four stack-to-pot and position features. |
| `actions`, `mask` | `7 × 5`, `7` | Slot index, call amount relative to the pot, log-scaled added chips, all-in indicator, and pot odds. The mask identifies available actions. |
| `film` | `11` | Three indicators for the live player count, three for postflop raise depth, one log-scaled amount owed relative to the pot, and four for preflop raise count. |

### Encoders and policy heads

The actor has **1,797,619 trainable parameters**. It combines the following encoders in a shared 384-wide representation.

| Encoder | Layers | Output |
| --- | --- | --- |
| Cards | A 24-channel local convolution, followed by separate 32-channel convolutions across suits and across ranks | 128 features |
| History | Event embeddings and numeric fields projected to width 64, with sinusoidal positions and two four-head Transformer layers. The encoder gathers the last event from each street and an attention-weighted summary of all events. | 128 features after adding the 20 history summary features |
| Seats | A projection to width 96 and two four-head Transformer layers over the valid seat tokens | 96 features for the acting seat and 96 for the masked seat mean |

The model normalizes those four outputs, the 73 public features, the 35 masked action features, and the six remaining structure features. It concatenates the resulting 562 features and applies a linear layer, layer normalization, and SiLU to obtain the shared representation.

The **open head** uses two 384-wide residual blocks, a final layer normalization, and a seven-logit output. The **facing-bet head** applies feature-wise linear modulation (FiLM) before its own pair of residual blocks and seven-logit output. Its `11 → 48 → 768` network produces a 384-element scale and shift. The head normalizes `shared × (1 + scale) + shift` before the residual blocks.

The fold slot selects the facing-bet head when available. A masked softmax assigns all probability mass to legal slots. The actor returns probabilities, and the router maps the available slots to concrete action types and chip amounts.

### Action slots

| Slot | Action | Availability |
| ---: | --- | --- |
| 0 | Fold | When chips are owed |
| 1 | Check or call | Check when the amount owed is zero. Call up to the stack when facing a bet. |
| 2 | One-third pot | Opening flop bet |
| 3 | Half pot | Legal opening bet or raise |
| 4 | Pot | Legal opening bet or raise |
| 5 | One-and-a-half pot | Opening turn or river bet when the all-in slot is unavailable |
| 6 | All-in | When aggression is legal and the effective remaining stack is below four times the pot |

A fractional raise adds the call amount first, then applies its fraction to the pot after that call. The menu checks minimum raise size, stack limits, and whether betting has reopened. It removes duplicate sizes after rounding. An action target is the player's **total contribution on the current street**.

## Privileged critic

The critic has **1,846,958 trainable parameters** and its own copy of the public encoder. It aligns visible cards with the board-first suit ordering used by its private tokens. Each private seat token has 52 binary hole-card entries followed by 12 statistics, including estimated pot share, relative rank, draw information, stack, and committed chips. Tokens are padded to four seats. Training targets use net stack change from the start of the flop, measured in big blinds and divided by a scale derived from pot size and effective remaining stack.

The critic concatenates each 64-element private token with the corresponding 21 public seat features and encodes the result with a 96-wide seat Transformer. The trunk combines the 384 public features, the acting and pooled privileged seat embeddings, 12 acting-seat statistics, and the current seven-action probability vector. A `595 → 384` projection and two residual blocks produce the critic context.

| Head | Output |
| --- | --- |
| Per-seat value | Two scalars for each live seat, one for expected cash return and one for the accumulated regularization cost. The cash values are projected so that their sum matches the available chip total after accounting for already-folded seats. |
| Action value | Seven action values for the acting player. The fold slot uses its known value, and the passive slot uses a simulator-computed value when checking or calling immediately ends the hand. |
| Actor advantage | Each legal action value minus the current policy's expected action value. The output is zero on unavailable slots. |

## Self-play and checkpoints

Training collects on-policy trajectories and synthetic facing-bet decisions. For each selected node, branch evaluation considers its legal actions and estimates their continuation values. It enumerates the first two decisions on the river, samples later river decisions, and uses the critic's moving average when a branch crosses to a new street. The actor update is regularized against a periodically synchronized anchor and backtracked to satisfy a KL limit. The V7.5 fine-tuning stage increases targeted preflop and facing-bet exposure, lowers the learning rates, and tightens the KL limit to 0.005. See [Training](training.md) for the recipe.

`current.pt` holds the actor state dictionary, round number, schema, and menu specification. `checkpoint.pt` also holds the critic, its exponential moving average, the actor anchor, and optimizer states. The router validates the schema and menu before loading tensors. Inference loads only the actor from the checkpoint and uses separately provisioned chart and equity assets.
