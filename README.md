# UltTTZero

An AlphaZero-style **Ultimate Tic Tac Toe** engine built with **Python, Numba, and PyTorch**, designed to train from scratch on a **free Google Colab T4 GPU in under 24 hours**.

## Architecture Highlights
- **Bitboard UTTT Engine (`Numba`)**: O(1) lookup-table win detection, zero Python object overhead, exact D4 (8×) symmetry augmentation.
- **Vectorized Batched MCTS (`Numba`)**: Runs 256 games in lockstep using flat Structure-of-Arrays arenas so the T4 GPU stays saturated with FP16 batch inference.
- **SE-ResNet (`PyTorch`)**: 6-block, 128-channel Squeeze-and-Excitation ResNet with a convolutional policy head, Win/Draw/Loss (WDL) value head, and a KataGo-inspired sub-board ownership auxiliary head.
- **Playout Cap Randomization**: Fast/full search split (50 vs 250 simulations) for ~2.5× faster self-play without sacrificing policy target quality.
- **Colab Resilience**: Automatic Google Drive checkpointing every iteration for seamless resume across disconnects.

See [SPEC.md](SPEC.md) for the complete technical specification.
