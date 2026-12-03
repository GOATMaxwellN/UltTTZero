# UltTTZero — Technical Specification

An AlphaZero-style Ultimate Tic Tac Toe (UTTT) engine built with **Pure Python + Numba MCTS + PyTorch**, engineered to train from scratch to strong superhuman play on a **free Google Colab T4 GPU (16 GB VRAM) within 24 hours**.

---

## 1. Goals & Constraints

- **Target Hardware**: Free Google Colab T4 (16 GB VRAM, 65 TFLOPS FP16 Tensor Cores, 2 vCPUs, ~12 GB RAM).
- **Training Budget**: ≤ 24 hours total wall-clock time (resumable across Colab session disconnects via Google Drive checkpointing).
- **Stack**: Python 3.10+, PyTorch (FP16 AMP), Numba (`@njit` CPU acceleration), NumPy. No C++/Rust build toolchain required.
- **Performance Target**: Beat a 1,000-rollout Pure MCTS baseline decisively (>90% win rate) and achieve strong tactical/strategic play against human players.

---

## 2. Game Rules & State Representation

### 2.1 Ultimate Tic Tac Toe Rules
- The board consists of a **3×3 macro-grid** of **3×3 local sub-boards** (81 cells total).
- **Coordinate System**:
  - Global grid coordinates `(r, c)` with `r, c ∈ [0, 8]`, flattened to action index `a = r * 9 + c ∈ [0, 80]`.
  - Sub-board index `b = (r // 3) * 3 + (c // 3) ∈ [0, 8]`.
  - Local cell index `l = (r % 3) * 3 + (c % 3) ∈ [0, 8]`.
- **Move Constraints**:
  - Player 1 (`X`) moves first on any of the 81 cells.
  - Playing in local cell `l` of any sub-board restricts the opponent's next move to sub-board `l`.
  - **Free Move**: If the target sub-board `l` is already won or full (drawn), the opponent may play in any empty cell of any **open** (undecided, non-full) sub-board.
- **Resolution**:
  - A sub-board is won by getting 3-in-a-row horizontally, vertically, or diagonally. No further moves are allowed in a won sub-board.
  - A sub-board with all 9 cells filled and no 3-in-a-row is marked **drawn/dead**.
  - The game is won by claiming 3 sub-boards in a row on the 3×3 macro-board (`+1` winner, `-1` loser).
  - If no open sub-boards remain and neither player has 3-in-a-row globally, the game is a **draw** (`0`).

### 2.2 Numba-Compiled Bitboard Representation
To eliminate Python object overhead inside MCTS, game states are represented as compact, fixed-size NumPy/Numba structs (bitboards):

| Field | Dtype / Shape | Description |
| :--- | :--- | :--- |
| `p1_boards` | `uint16[9]` | 9-bit mask of Player 1 marks per sub-board |
| `p2_boards` | `uint16[9]` | 9-bit mask of Player 2 marks per sub-board |
| `p1_macro` | `uint16` | 9-bit mask of sub-boards won by Player 1 |
| `p2_macro` | `uint16` | 9-bit mask of sub-boards won by Player 2 |
| `dead_macro` | `uint16` | 9-bit mask of drawn/full sub-boards |
| `active_board` | `int8` | Forced sub-board `0..8`, or `-1` for free move |
| `player` | `int8` | Current player (`0` = P1, `1` = P2) |
| `terminal` | `int8` | `0` = ongoing, `1` = P1 win, `-1` = P2 win, `2` = draw |

- **O(1) Win Detection**: Precomputed 512-entry lookup table `WIN_LUT[512]` (`uint8`) for all `2^9` 3×3 bitmasks.
- **D4 Symmetry Group**: UTTT is strictly invariant under all 8 symmetries of the square (4 rotations × 2 reflections) applied simultaneously to the 9×9 board and the 81-element policy vector `π`. We apply random D4 augmentation on-the-fly during training for an **8× effective data multiplier** at zero memory cost.

---

## 3. Neural Network Architecture

### 3.1 Canonical Input Tensor
All states are encoded from the **current player's perspective** (`me` vs `opp`) as a `(7, 9, 9)` float tensor:

| Plane | Description |
| :---: | :--- |
| `0` | Current player's pieces (`1.0` where occupied) |
| `1` | Opponent's pieces (`1.0` where occupied) |
| `2` | Legal moves mask (`1.0` on all legal cells; encodes active sub-board) |
| `3` | Sub-boards won by current player (`1.0` across all 9 cells of each won sub-board) |
| `4` | Sub-boards won by opponent (`1.0` across all 9 cells of each lost sub-board) |
| `5` | Drawn/dead sub-boards (`1.0` across all 9 cells of each drawn sub-board) |
| `6` | Free-move indicator (all `1.0` if `active_board == -1`, else `0.0`) |

### 3.2 Backbone: SE-ResNet (KataGo-Inspired)
Because a move in one sub-board immediately directs play to a distant sub-board, pure local 3×3 convolutions propagate global context slowly. Adding **Squeeze-and-Excitation (SE)** blocks gives every residual block global 9×9 receptive context at minimal FLOP cost.

- **Stem**: `Conv2d(7 → 128, 3×3, pad=1)` → BatchNorm → ReLU
- **Trunk**: **6 Residual SE-Blocks** (`channels = 128`, SE reduction ratio `r = 4`):
  - `Conv(3×3) → BN → ReLU → Conv(3×3) → BN → GlobalAvgPool → FC(128→32) → ReLU → FC(32→128) → Sigmoid (channel scale) → Residual Add → ReLU`
- **Size**: ~1.8M parameters (~7 MB FP32, ~3.5 MB FP16).

### 3.3 Multi-Task Output Heads
1. **Policy Head (Fully Convolutional)**:
   - `Conv2d(128 → 32, 1×1)` → BN → ReLU → `Conv2d(32 → 1, 1×1)` → Flatten `(81,)`.
   - Illegal actions are masked to `-inf` before softmax.
2. **Value Head (WDL — Win / Draw / Loss)**:
   - `Conv2d(128 → 32, 1×1)` → BN → ReLU → Flatten `(2592,)` → `Linear(2592 → 128)` → ReLU → `Linear(128 → 3)`.
   - Trained with cross-entropy against one-hot game outcome `[Win, Draw, Loss]`.
   - Scalar value for MCTS: `v = P(Win) - P(Loss) ∈ [-1, 1]`.
3. **Auxiliary Sub-Board Ownership Head (Training Only)**:
   - `Conv2d(128 → 32, 3×3, stride=3)` (maps 9×9 directly to the 3×3 macro-board!) → BN → ReLU → `Conv2d(32 → 3, 1×1)` → `(9, 3)` logits.
   - Predicts final status of each of the 9 sub-boards (`Me / Opp / Draw`) at game end.
   - Provides **9× denser spatial supervision** per game, accelerating early convergence dramatically. Skipped during self-play inference.

### 3.4 Loss Function
$$\mathcal{L} = \mathcal{L}_{\text{policy}}(\pi, \hat{p}) + 1.5 \, \mathcal{L}_{\text{WDL}}(z, \hat{v}) + 0.3 \, \mathcal{L}_{\text{aux}}(o_{\text{sub}}, \hat{o}_{\text{sub}}) + \lambda \|\theta\|_2^2$$
- Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)` with linear warmup + cosine annealing.
- Mixed precision: `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`.

---

## 4. High-Throughput Batched Numba MCTS

Naive 1-game-at-a-time Python MCTS starves a T4 GPU (~300 evals/sec). To saturate the T4's Tensor Cores in Pure Python + Numba:

### 4.1 Vectorized Parallel Self-Play
- Run **`G = 256` simultaneous games** in lockstep.
- All MCTS trees live in **preallocated flat NumPy arrays** (Structure-of-Arrays arena: `N`, `W`, `P`, `children`, `parent`, `action`, `expanded`), accessed exclusively inside `@njit` functions — zero Python object allocation during search.
- **Lockstep Simulation Step**:
  1. **Select (`@njit`)**: For each of the `G` games, traverse from root to an unexpanded leaf using PUCT:
     $$a^* = \arg\max_a \left( Q(s,a) + c_{\text{puct}} \, P(s,a) \frac{\sqrt{\sum_b N(s,b)}}{1 + N(s,a)} \right)$$
     with First-Play Urgency (`FPU = V_parent - fpu_reduction`, `fpu_reduction = 0.25`) for unvisited nodes and `c_puct = 1.5`.
     Encode leaf states directly into a preallocated contiguous `(G, 7, 9, 9)` float32 buffer. (Terminal leaves backpropagate immediately without GPU calls.)
  2. **Evaluate (PyTorch GPU FP16)**: Single batched forward pass on the T4 for all non-terminal leaves (`batch_size ≤ 256`).
  3. **Expand & Backpropagate (`@njit`)**: Apply legal masks, normalize policy priors, expand leaves, and backpropagate `v` with alternating sign up to each root.

### 4.2 Playout Cap Randomization (KataGo Efficiency Trick)
- On **75%** of plies: run a **fast search** (`N_fast = 50` sims, no Dirichlet noise) to advance games rapidly. Do **not** record policy targets for training.
- On **25%** of plies: run a **full search** (`N_full = 250` sims, Dirichlet noise `α = 0.3, ε = 0.25` at root) and store `(state, π_MCTS, z, subboard_outcomes)` in the replay buffer.
- **Effect**: Average cost drops to **100 sims/ply** (~2.5× more games/hour) while training exclusively on sharp 250-sim policy targets.

### 4.3 Exploration & Move Selection
- Temperature `τ = 1.0` for the first `12` plies of each game (proportional sampling from `N^(1/τ)`), then `τ → 0` (argmax) for remaining plies.
- Subtree reuse: optional clean reset per ply vs root promotion; flat arena reset per ply is default for simplicity and zero memory fragmentation (with optional subtree copy if profiling shows benefit).

---

## 5. Compute Budget & 24-Hour Colab T4 Schedule

### 5.1 Throughput Estimate (Colab T4)
- **Batch size 256 FP16 forward pass** (6-block, 128-ch SE-ResNet): ~12–18 ms on T4.
- **Numba MCTS select + expand + backprop** (256 trees): ~3–6 ms on 2 Colab vCPUs.
- **Combined step**: ~20–25 ms → **~10,000 evals/sec** (conservatively **~7,500–8,000 evals/sec** with overhead).
- **Average UTTT game**: ~45 plies × 100 avg sims = **4,500 evals/game**.
- **Self-play rate**: ~1.6 games/sec ≈ **~5,500–6,000 games/hour**.

### 5.2 Training Iteration Schedule
| Parameter | Value |
| :--- | :--- |
| Games per iteration | `1,024` (4 batches of `G = 256` games) |
| Time per iteration (self-play) | ~10–12 minutes |
| Replay buffer capacity | `250,000` full-search positions (FIFO ring buffer) |
| Training per iteration | `2` epochs over recent window (or `500` gradient steps, batch size `512`) ≈ ~25 seconds |
| Total iterations in 16–20 hours | **80–100 iterations** (~80,000–100,000 games, ~1M full-search positions, ~8M with D4 symmetries) |

### 5.3 Colab Session Resilience
- Mount Google Drive at `/content/drive/MyDrive/UltTTZero/`.
- After every iteration (~12 min), atomically save:
  - `latest.pt`: model weights, optimizer, scaler, scheduler, iteration number.
  - `replay_buffer.npz`: compact bitboard states + policy/value/aux targets (~35 MB compressed).
  - `metrics.csv`: losses, game lengths, draw rates, Elo benchmarks.
  - Milestone weights every 10 iterations (`iter_010.pt`, `iter_020.pt`, ...).
- Resuming after a Colab disconnect requires a single command: `python -m ulttt.train --config config.yaml --resume`.

---

## 6. Evaluation & Interactive Play

- **Baselines (`ulttt/eval.py`)**:
  1. `RandomAgent`: Uniform random legal move.
  2. `HeuristicAgent`: Fast rule-based tactical UTTT bot (immediate local/global wins, blocks, free-move avoidance).
  3. `PureMCTSAgent`: Numba-compiled UCT with 500–1,000 random rollouts (strong non-neural benchmark).
- **Arena Benchmarking**:
  - Every 5 iterations, play 60 games (30 as P1, 30 as P2, randomized first 2 plies) against `PureMCTSAgent(500)` and the previous milestone checkpoint. Log win/draw/loss rates and approximate Elo.
- **Human vs AI CLI (`ulttt/cli.py`)**:
  - Clean 9×9 ASCII/ANSI terminal board showing sub-board borders, highlighted legal target sub-board, engine WDL win/draw/loss probabilities, and top-3 MCTS candidate moves.

---

## 7. Repository Layout

```text
UltTTZero/
├── README.md                 # Overview, setup, and Colab T4 instructions
├── SPEC.md                   # This technical specification
├── requirements.txt          # Pinned lightweight dependencies
├── config.yaml               # T4 production preset + fast local debug preset
├── ulttt/
│   ├── __init__.py
│   ├── game.py               # Numba bitboard UTTT engine + D4 symmetries
│   ├── mcts.py               # Numba flat-arena batched MCTS + playout cap
│   ├── model.py              # PyTorch SE-ResNet (policy, WDL value, aux head)
│   ├── selfplay.py           # Vectorized G-game self-play + ring replay buffer
│   ├── train.py              # AlphaZero training loop + Drive checkpoint/resume
│   ├── eval.py               # Baselines (Random, Heuristic, Pure MCTS) & arena
│   └── cli.py                # Human vs AI terminal interface
├── tests/
│   ├── test_game.py          # Rules, free moves, terminal states, D4 symmetries
│   ├── test_mcts.py          # PUCT, terminal backprop, batched equivalence
│   └── test_model.py         # Shapes, illegal masking, FP16, D4 equivariance
└── notebooks/
    └── colab_train.ipynb     # One-click Colab T4 training & Drive resume notebook
```
