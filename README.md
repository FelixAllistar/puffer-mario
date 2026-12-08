# Puffer Mario — Zero-Demo Reinforcement Learning for Super Mario Bros.

**Train agents from scratch—with zero human demonstrations or TAS movies—to speedrun Super Mario Bros. across full 32-level Warpless, Any%, and New-Game Minus World glitches, verified frame-for-frame on a real NES emulator.**

> [!NOTE]
> **Built on [PufferLib](https://github.com/PufferAI/PufferLib) by Joseph Suarez and PufferAI.**  
> This project is powered by the PufferLib 5.0 C/CUDA training engine (`src/`), vectorized environment stack, PPO, Protein hyperparameter sweeps, and GPU RND implementation. None of the throughput or sample efficiency here would exist without Joseph Suarez's architecture and leadership in PufferLib.

---

## Verified Real-NES Benchmarks (`sim2rom` / QuickNES)

Every result below was evaluated by replaying the trained policy's raw controller inputs inside an unmodified QuickNES 6502 emulator (`sim2rom`) starting cleanly from **New Game (`1-1`)**, with **`obs_strict = 1`** (zero hidden RAM leaks) and **0 sim-to-NES mismatches**.

| Category | Verified Result | Deathless Rate | Fastest Clear | Sim / NES Mismatches | Recipe |
|---|---|---|---|---|---|
| **32-Level Warpless** (`1-1` → `8-4`, 0 warps) | **118 / 128 (92.2%)** | 67 / 128 (52.3%) | **19m 54.7s** | 0 | [`recipes/warpless_32.sh`](recipes/warpless_32.sh) |
| **Any% Speedrun** (`1-1` → `1-2` → `4-1` → `4-2` → `8-1..8-4`) | **127 / 128 (99.2%)** | 95 / 128 (74.2%) | **5m 34.6s** (med 5m 39.9s) | 0 | [`recipes/any_percent.sh`](recipes/any_percent.sh) |
| **New-Game Minus World** (`1-1` → `1-2` wall-clip → World `-1`) | **64 / 64 (100.0%)** | 63 / 64 (98.4%) | **1m 12.1s** | 0 | [`recipes/minus_world.sh`](recipes/minus_world.sh) |

---

## How It Works (The Full Technical Stack, Explained Simply)

Standard PPO gets stuck in World `1-1` or falls apart on pipe transitions and castle mazes. Solving all three Mario categories from raw pixels/tiles without human demos comes down to five concrete mechanisms working together:

### 1. Recompiled 6502 Engine & Zero-Leak Observation (`obs_strict = 1`)
- **Static 6502 → C++/CUDA Recompiler (`ocean/mario_sim/`):** Instead of emulating NES video hardware (PPU) millions of times per second, `setup.sh` translates your own `smb1.nes` + `smbdis.asm` disassembly into native C++/CUDA step logic. Even on consumer GPUs, training runs at hundreds of thousands of NES frames per second while matching QuickNES bit-for-bit on gameplay physics.
- **Zero-Leak Observations (`obs_strict = 1`):** NES RAM holds internal timers, collision bits, and hidden invisible blocks (such as the `4-2` beanstalk block or fake brick gaps). Under `obs_strict = 1` (`mario_sim.h`, `observation.h`), hidden timers and frame counters (`inputs 44–45`) are zeroed out, and visually identical special tiles (`0x44`, `0x5f`, `0x60` → `0x00`; `0x47` → `0x52`) are collapsed so the policy cannot cheat with internal emulator state. A recurrent **GRU** encoder tracks velocity, animation timing, and castle maze memory purely from sequential screen observations.

### 2. Three-Tier Prioritized Level Replay (PLR) & Regret
Rather than replaying `1-1` forever after every single death, the trainer maintains an archive of reachable game states across all 32 levels (`pool_archive = 1`) and scores which frontier state to practice next using three signals:
1. **Learnability `p(1 − p)`:** Highest when the agent succeeds ~50% of the time—near `0` for states that are already mastered (`p ≈ 1`) or currently impossible (`p ≈ 0`).
2. **MaxMC Value Regret:** Compares the critic's predicted value against the best Monte Carlo return actually observed from that cell, highlighting spots where occasional lucky trajectories prove a better line exists.
3. **Staleness:** Decays priority boosts slowly (`pool_staleness = 0.3`) so mastered earlier worlds keep getting refreshed and never suffer catastrophic forgetting.

![PLR Curriculum and Flagpole Credit Assignment](docs/scene1_plr_t19.0.png)

In addition, **`reward_on_exit = 1` + situational `exit_reward`** fixes naive flagpole credit assignment—making sure underground exits, warp pipes (`1-2`, `4-2`), and castle bridges (`8-4` maze) register proper transitions instead of letting safe early deaths or wrong pipes dominate value estimates. All 6 SMB1 sub-area transition pairs and the `8-4` castle loop coordinate are built directly into `mario_sim.h` (`smb_setup_teacher`), so **no external `.fm2` movie file is required**.

### 3. Adaptive Quadtree Archive Cells & `ad_stuck` Splitting
A fixed `256 px` wide bucket treats an empty bridge and a Hammer Bro ambush right before the flagpole as the same state. **Adaptive cells** fix this by automatically zooming in only where gameplay physics split outcomes:

![Adaptive Quadtree Split on World 4-4 Castle Maze](docs/scene2_cells_t10.5.png)

- **Variance-Driven Splits (`|z| ≥ 3.0`) & Merges (`|z| < 1`):** Whenever one quadrant of an `(area, x, y)` box has significantly different survival return (`|z| ≥ 3.0`) from its siblings, the cell subdivides recursively up to `pool_archive_max_level` (`level 3` = `32 × 32 px` for Warpless; `level 5` = `8 × 8 px` for pixel-precise Any% and Minus World wall-clips). Cells merge back once returns uniformize.
- **`ad_stuck` Escapes:** When an archive cell repeatedly fails (`pool_archive_stuck_attempts = 200`, or `60–150` for glitches), it forcibly splits/focuses so the agent can isolate the exact sub-tile pixel (or right castle pipe in `4-4` / `7-4` / `8-4`) needed to survive.

![32-Level Warpless Ablation Matrix](docs/chart_warpless_matrix.png)

### 4. Go-Explore Bursts + GPU RND + Glitch Discovery
Even with adaptive cells, some progression hinges on non-obvious exploration—like jumping to hit an invisible beanstalk block in `4-2` or crouch-jumping backward into a ceiling pipe for Minus World:
- **GPU Random Network Distillation (`train.icm = 2` in `src/icm.cu`):** Gives normalized intrinsic reward (`icm_normalize = 1`, `icm_scale = 0.25–0.3`, predictor update fraction `icm_keep = 0.0078125`) whenever the policy visits novel RAM/entity configurations.
- **Go-Explore Sticky Bursts (`pool_explore = 1`):** Injects structured multi-frame exploration bursts (`pool_explore_hold = 10` for crouch-clips) from high-frontier cells before switching back to the learned policy.
- **Glitch Reward Filter (`glitch_pay = 20.0` in `game.h`):** Rewards genuine World `-1` (`1-2` wall-clip) entries while rejecting false warp-zone shortcuts (`wrong_mw_exit`).

![World 4-2 Exploration Breakthrough: RND vs Go-Explore Bursts](docs/chart_rnd_vs_burst.png)

### 5. Two-Stage Speedrun Polish (`pool_continue`)
Once Stage 1 learns full-route survival and glitch mechanics across all target levels, **Stage 2**:
1. Turns off exploration noise (`train.icm = 0`, `pool_explore = 0` for Warpless and Any%).
2. Enables **cross-level continuations** (`pool_continue = 1`, `pool_continue_share = 0.75`) so the GRU sees seamless transitions between worlds (`1-1 → 1-2 → ... → 8-4`).
3. Adds frame-time pressure (`time_bonus` / `time_target_frames`) and lowers learning rate (`0.00025`) to compress trajectories into true speedruns.

---

## Quick Start

### 1. Supply Your Own Game Inputs
Because this repository contains **no copyrighted Nintendo binaries or disassemblies**, place your own copies of these two files under `inputs/` (verified by SHA-256 in `setup.sh`):

| Path | Description | Expected SHA-256 |
|---|---|---|
| `inputs/smb1.nes` | Super Mario Bros. (Japan, USA) NES ROM | `0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea` |
| `inputs/smbdis.asm` | doppelganger's annotated SMB disassembly (`SMBDIS.ASM`) | `e5c17c42783f430029ab90aa37c73d51c2c320898e533b3ff196dad38c50ae42` |

*(No `.fm2` TAS movie or external practice bank is needed.)*

### 2. Build Everything
```sh
./setup.sh
```
This checks SHA-256 hashes, downloads `raylib-5.5_linux_amd64` if needed, builds QuickNES (`ocean/retro`), translates your ROM into C++/CUDA (`ocean/mario_sim`), builds the level-start bank and `sim2rom`, and compiles `./puffer` via [`build.sh`](build.sh).

### 3. Train a Speedrunner (Saved Preset Configs or Two-Stage Scripts)

All three verified presets are saved as standalone, human-editable `.ini` files alongside the live default [`config/mario_sim.ini`](config/mario_sim.ini). See **[`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md)** for what every knob controls, how to turn features on/off, GPU scaling, and which flags are legacy/unused.

| Category | Saved `.ini` Preset | Two-Stage Script | Direct Stage 1 Command |
|---|---|---|---|
| **32-Level Warpless** | [`config/warpless_32.ini`](config/warpless_32.ini) | [`recipes/warpless_32.sh`](recipes/warpless_32.sh) | `OMP_NUM_THREADS=28 ./puffer train --config config/warpless_32.ini` |
| **Any% Speedrun** | [`config/any_percent.ini`](config/any_percent.ini) | [`recipes/any_percent.sh`](recipes/any_percent.sh) | `OMP_NUM_THREADS=24 ./puffer train --config config/any_percent.ini` |
| **Minus World** | [`config/minus_world.ini`](config/minus_world.ini) | [`recipes/minus_world.sh`](recipes/minus_world.sh) | `OMP_NUM_THREADS=24 ./puffer train --config config/minus_world.ini` |
| **Live Default Config** | [`config/mario_sim.ini`](config/mario_sim.ini) | — | `OMP_NUM_THREADS=28 ./puffer train` |

Run both stages automatically (auto-detecting CPU threads):
```sh
./recipes/warpless_32.sh      # 32-level True Warpless (Stage 1 + Stage 2 speed polish)
./recipes/any_percent.sh      # Continuous 1-1 Any% (1B explore + 350M speed polish)
./recipes/minus_world.sh      # New-Game Minus World (1-1 -> 1-2 wall-clip -> World -1)
```

Or launch `./puffer train --config ...` directly with any override (e.g. scaled down for a 3–8 GB GPU):
```sh
OMP_NUM_THREADS=8 ./puffer train --config config/warpless_32.ini \
    --vec.num_threads=8 --vec.total_agents=1024 --train.minibatch_size=2048
```
`vec.num_threads` must equal `OMP_NUM_THREADS` and be a multiple of `vec.num_buffers` (`4`). Checkpoints write to `checkpoints/mario_sim/<run_id>/` and effective merged configs to `logs/mario_sim/`.

---

## Real-NES Evaluation & Video Capture

Score any checkpoint across all 32 levels (1,024 fixed episodes = 32 × 32) or pure New-Game (`1-1`) runs inside QuickNES:
```sh
# Export the zero-leak observation mode used during training (`obs_hide`, `obs_velocity`, `obs_strict`):
export SIM2ROM_OBS_HIDE=1 SIM2ROM_OBS_VELOCITY=1 SIM2ROM_OBS_STRICT=1

# 1,024-episode full-game sweep eval
python3 ocean/mario_sim/sweep_worker.py --eval logs/mario_sim/<run_id>.ini checkpoints/mario_sim/<run_id>/<ckpt>.bin eval_out/

# Direct QuickNES evaluation into output directory `eval_out/new_game/` (64 full-game runs)
build/mario_sim/fpg/sim2rom checkpoints/mario_sim/<run_id>/<ckpt>.bin logs/mario_sim/<run_id>.ini eval_out/new_game 64 137 0 new-game 0 game
```

Capture multi-attempt ghost overlay videos directly from QuickNES:
```sh
make -f video/Makefile
build/video/ghost_capture CHECKPOINT.bin config/mario_sim.ini 1-1 32 captures/1-1
python3 video/ghosts.py captures/1-1 ghosts_1-1.mp4     # requires numpy, Pillow, ffmpeg
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`ocean/mario_sim/`](ocean/mario_sim/) | Environment (`mario_sim.h`, `game.h`, `observation.h`), 6502 static translator, archive/PLR teacher, real-NES evaluators (`sim2rom*.cpp`) |
| [`ocean/retro/`](ocean/retro/) | QuickNES emulator core (LGPL-2.1) and NES validation helpers |
| [`src/`](src/) | **PufferLib 5.0** C/CUDA trainer (PPO, Protein sweeps, GPU RND/ICM in [`src/icm.cu`](src/icm.cu)) |
| [`config/`](config/) | Live [`mario_sim.ini`](config/mario_sim.ini), [`default.ini`](config/default.ini), plus saved [`warpless_32.ini`](config/warpless_32.ini), [`any_percent.ini`](config/any_percent.ini), and [`minus_world.ini`](config/minus_world.ini) |
| [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md) | Master guide to active knobs, category diffs, GPU scaling, and legacy/deprecated flags |
| [`recipes/`](recipes/) | Verified training pipelines (`warpless_32.sh`, `any_percent.sh`, `minus_world.sh`) |
| [`docs/`](docs/) | Visual charts and architecture diagrams used in documentation |
| [`video/`](video/) | Multi-attempt NES ghost overlay capture and MP4 compositor |

---

## Credits & Legal

- **PufferLib ([github.com/PufferAI/PufferLib](https://github.com/PufferAI/PufferLib)):** Created and led by **Joseph Suarez** and **PufferAI** (`LICENSE.PufferLib`). This codebase builds directly on PufferLib 5.0's C/CUDA engine.
- **Third-Party Components:** See [`THIRD_PARTY.md`](THIRD_PARTY.md) for QuickNES (LGPL-2.1), raylib (zlib), and `smbdis.asm` disassembly attribution.
- **License:** MIT ([`LICENSE`](LICENSE)), except QuickNES (`ocean/retro/nes_emu/`, LGPL-2.1). **No Nintendo ROMs, disassemblies, TAS movies, or ROM-derived binaries ship in this repository**; all generated outputs stay inside git-ignored `build/`.
