# Super Mario Bros. RL (Recompiled 6502 Simulator + PufferLib 5.0)

Reinforcement learning on **Super Mario Bros. (NES)** — full 32-level Warpless, continuous 1-1 Any% (warp route), and New-Game Minus World — trained from scratch on a C++/CUDA recompilation of the game's own 6502 code, generated locally from your own ROM.

Every headline result is verified frame-by-frame on the **real game inside QuickNES** (`0` CPU/RAM mismatches).

## Verified Real-NES Results (Strict Zero-Leak Encoder)

All policies use `obs_strict = 1` (2-layer `256`-wide GRU policy over on-screen objects, velocities, and local tile grid — no hidden RAM/ROM leaks) and are evaluated on continuous New Game runs in the QuickNES emulator with fixed seeds and sampled actions:

| Category | Whole-Game Win Rate | Deathless | Best Time (Real NES) | Median | NES Mismatches | Recipe |
|---|---:|---:|---:|---:|---:|---|
| **32-Level True Warpless** (`1-1 → 8-4`, 0 warps) | **118 / 128 (92.2%)** | 67 / 128 (52.3%) | **19m 54.7s** | — | 0 | [recipes/warpless_32.sh](recipes/warpless_32.sh) |
| **Continuous `1-1` Any%** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1 → 8-2 → 8-3 → 8-4`) | **127 / 128 (99.2%)** | 95 / 128 (74.2%) | **5m 34.6s** | 5m 39.9s | 0 | [recipes/any_percent.sh](recipes/any_percent.sh) |
| **New-Game Minus World** (`1-1 → 1-2` wall-clip glitch) | **64 / 64 (100.0%)** | 63 / 64 (98.4%) | **1m 12.1s** | — | 0 | [recipes/minus_world.sh](recipes/minus_world.sh) |

## Method Overview

- **Exact 6502 Recompiler:** `ocean/mario_sim/generate_runtime.py` translates the NES ROM's 6502 program into native C++ (`logic_cpu.a`) and optional CUDA. Every simulated frame matches QuickNES CPU-visible state bit-for-bit, verified by `sim2rom` / `sim2rom_d11`.
- **Strict Semantic Policy:** Reads Mario, on-screen enemies, velocities, and the nearby tile window (`obs_strict = 1`, `obs_velocity = 1`, `obs_hide = 1`). Picks one of 64 NES button combinations every 4 frames (frame-skip 1 / 60 Hz also supported).
- **Curriculum (PLR + Adaptive Quadtree Cells + Go-Explore Bursts + RND):**
  - No hand-made start states. Training starts from generated level starts (`pool_generate = 1`) and maintains an archive of states from its own episodes.
  - **Adaptive Quadtree Cells:** Per-level `(x, y)` cells split dynamically where quadrant outcomes diverge (`|z| >= 3`), plus optional stuck-pressure splitting (`pool_archive_stuck_attempts`) when a level fails >95%.
  - **Line + Cell Priority (`pool_blocks = 4`, `pool_regret = 1`):** Picks harder levels by failure rate, splits budget between level starts and archive cells by `p(1 - p)`, and ranks cells by MaxMC regret + staleness.
  - **Go-Explore Bursts (`pool_explore = 1`) + GPU RND (`train.icm = 2`):** Sticky random-action bursts from archive states paired with two-head Random Network Distillation (non-episodic intrinsic value head) discover hidden routes like the `4-2` beanstalk → `8-1` warp zone and the `1-2` Minus World wall-clip from scratch.

## Requirements

- Linux x86-64 and an NVIDIA GPU (trains at ~300K–380K decisions/sec on a modern desktop CPU + RTX 40/50-series GPU; builds and trains down to GTX 1060).
- CUDA 12 or 13, `clang`/`clang++`, `libomp-dev`, NCCL (`libnccl-dev` or `pip install nvidia-nccl-cu12`), `zlib1g-dev`, `libgl1-mesa-dev`, `python3`, `curl` (`ccache` optional).
- Three user-supplied inputs (never shipped in this repo; `setup.sh` verifies SHA-256):

| Path | What | SHA-256 |
|---|---|---|
| `inputs/smb1.nes` | Super Mario Bros. (Japan, USA) NES ROM | `0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea` |
| `inputs/smbdis.asm` | SMBDIS.ASM (doppelganger's annotated disassembly) | `e5c17c42783f430029ab90aa37c73d51c2c320898e533b3ff196dad38c50ae42` |
| `inputs/smb_warpless_aknell.fm2` | FCEUX movie of [TASVideos 3728M](https://tasvideos.org/3728M) | `99419de008da6fee1f944c3b14b1f2f6d011b2089aa8be6cc56a46768c66ffff` |

The disassembly provides labels for the 6502 translator. The movie supplies only the castle-maze loop table (`4-4`, `7-4`, `8-4`); training never starts from TAS states.

## Quick Start

```sh
./setup.sh                    # generate recompiled sim, build banks, evaluator, and ./puffer
./recipes/warpless_32.sh      # 32-level Warpless from scratch
./recipes/any_percent.sh      # Continuous 1-1 Any% from scratch + Stage 2 speedrun polish
./recipes/minus_world.sh      # New-Game Minus World (1-1 -> 1-2 wall-clip)
```

Or run the trainer directly with any INI override:

```sh
OMP_NUM_THREADS=20 ./puffer train --vec.num_threads=20 --game.obs_strict=1
```

`vec.num_threads` must equal `OMP_NUM_THREADS` and be a multiple of `vec.num_buffers` (`4`). Checkpoints write to `checkpoints/mario_sim/<run_id>/` and logs to `logs/mario_sim/`.

## Real-NES Evaluation & Video Capture

Score any checkpoint on 1,024 fixed level attempts (32 levels × 32 attempts) in QuickNES:

```sh
python3 ocean/mario_sim/sweep_worker.py --eval logs/mario_sim/<run_id>.ini checkpoints/mario_sim/<run_id>/<ckpt>.bin eval_out/
```

Build the real-NES video renderer (`ocean/mario_sim/sim2rom_video.cpp`) or ghost-overlay compositor (`video/`):

```sh
make -f video/Makefile
build/video/ghost_capture CHECKPOINT.bin config/mario_sim.ini 1-1 32 captures/1-1
python3 video/ghosts.py captures/1-1 ghosts_1-1.mp4     # requires numpy, Pillow, ffmpeg
```

## Repository Layout

| Path | Description |
|---|---|
| `ocean/mario_sim/` | Environment (`mario_sim.h`, `game.h`, `observation.h`), 6502 translator, start generator, real-NES evaluators (`sim2rom*.cpp`) |
| `ocean/retro/` | QuickNES emulator core (LGPL-2.1) and ROM/NES helpers |
| `src/` | PufferLib 5.0 C/CUDA trainer (PPO, Protein sweeps, GPU RND/ICM in `src/icm.cu`) |
| `config/` | `default.ini` and `mario_sim.ini` with full inline parameter documentation |
| `recipes/` | Ready-to-run training scripts for Warpless, Any%, and Minus World |
| `video/` | Multi-attempt ghost overlay capture & compositing tools |

## License and Legal

MIT (`LICENSE`), except `ocean/retro/nes_emu/` (QuickNES, LGPL-2.1 — see `THIRD_PARTY.md`). No Nintendo code, ROMs, disassemblies, or ROM-derived binaries ship in this repository; all generated files stay inside git-ignored `build/`.
