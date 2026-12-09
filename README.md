# Puffer Mario

Zero-demo RL for Super Mario Bros. across full 32-level Warpless, Any%, and New-Game Minus World, verified frame-for-frame on QuickNES.

> [!NOTE]
> **Built on [PufferLib](https://github.com/PufferAI/PufferLib) by Joseph Suarez and PufferAI.**  
> I had to mangle the beautiful, tradcoded core, but this should be adaptable into your own slopfork.  
> It is still a mess from all the ablations, but the scripts work.  
> Hypers are no longer optimized.

---

## Verified Real-NES Benchmarks (`sim2rom` / QuickNES)

Evaluated by replaying raw policy inputs from **New Game (`1-1`)** inside an unmodified QuickNES 6502 emulator (`obs_strict = 1`, `0` sim-to-NES mismatches).

| Category | Verified Result | Deathless | Fastest Clear | Mismatches | Config / Script |
|---|---|---|---|---|---|
| **32-Level Warpless** (`1-1` → `8-4`) | **118 / 128 (92.2%)** | 67 / 128 (52.3%) | **19m 54.7s** | 0 | [`warpless_32.ini`](config/warpless_32.ini) / [`warpless_32.sh`](recipes/warpless_32.sh) |
| **Any%** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1..8-4`) | **127 / 128 (99.2%)** | 95 / 128 (74.2%) | **5m 34.6s** (med 5m 39.9s) | 0 | [`any_percent.ini`](config/any_percent.ini) / [`any_percent.sh`](recipes/any_percent.sh) |
| **New-Game Minus World** (`1-1 → 1-2` wall-clip) | **64 / 64 (100.0%)** | 63 / 64 (98.4%) | **1m 12.1s** | 0 | [`minus_world.ini`](config/minus_world.ini) / [`minus_world.sh`](recipes/minus_world.sh) |

---

## How It Works

### 1. Faithful-but-Slow 6502 Recompiler
`setup.sh` statically translates your `smb1.nes` + `smbdis.asm` disassembly into C++/CUDA (`ocean/mario_sim/`) that matches QuickNES bit-for-bit on physics and RAM edge cases (`0` mismatches).
- **Why this trade-off:** Most fast NES ports optimize away hardware quirks, whereas this was built to try glitch hunting directly against real 6502 behavior.
- **Caveat:** Faithful 6502 translation is much slower than a hand-written C Mario engine, and glitch hunting did not turn up any unknown SMB1 glitches. If you just want raw RL throughput rather than bit-exact NES glitches, you should probably swap in a faster environment and keep the training/curriculum stack.

### 2. What the Agent Sees (`obs_strict = 1`) & Encoder Architecture
No raw PPU pixels and **zero HUD state** (`score`, `coins`, `world`, `time`) ever enter the network. Instead, `observation.h` extracts `1,461` structured values (`7,371` expanded features inside [`encoder.cu`](ocean/mario_sim/encoder.cu)) across three branches:

![What the Policy Sees on a Real NES Frame](docs/obs_what_it_sees.png)

1. **Player Vector (`64` floats → `Linear 32`):** Screen-relative position, velocity (`vx`, `vy`), subpixel phase, body height (`16`/`24`/`32`), ground/duck/climb/swim flags, hitbox, and relative flagpole/vine/shaft offsets. Under `obs_strict = 1`, `16` internal bytes (frame clock `[44]`, interval timer `[45]`, collision/RNG latches) are zeroed.
2. **Playfield Terrain Grid (`17 × 13` metatiles × `12` channels → `2× Conv2d` → `64`):** Covers the `256 × 208 px` viewport below the HUD with 12 semantic channels (`known`, `visible`, `solid`, `breakable`, `pipe/ledge`, `climbable`, `vine/flag`, `coin`, `spring`, `coverage`, `rel_dx`, `rel_dy`). Under `obs_strict = 1`, visually identical hidden/special tiles (`0x44`, `0x5f`, `0x60` → `0x00` empty; `0x47` → `0x52` brick) collapse so hidden blocks like the `4-2` beanstalk cannot leak.
3. **Entity Slots (`≤49` active slots × `[23 geom + Emb(72)]` → `Shared MLP 32→32` → `65`):** Compacted active slots (`36` enemy/firebar/Bowser + `9` hammers + `2` fireballs + `2` bouncing blocks) feed `(type, dx, dy, w, h, vx, vy, state_bits, direction, active)` with `timer`/`interval`/`collision` zeroed under `obs_strict = 1`, then aggregate via **Masked Max (`32`) + Mean (`32`) + Count/128 (`1`)**.
4. **Recurrent Trunk (`[161]` → `2-layer 256-wide MinGRU` → `64` actions + `V(s)`):** Concatenates all three branches into a `256 × 2` `MinGRU` (`policy.c`), carrying velocity and castle-maze turns across `frame_skip = 4` (`15 Hz`) decisions.

![Policy Encoder & MinGRU Architecture](docs/encoder_architecture.png)

### 3. Three-Tier Prioritized Level Replay (PLR) & Regret
Rather than replaying `1-1` forever after every single death, the trainer maintains an archive of reachable game states across all 32 levels (`pool_archive = 1`) and scores which frontier state to practice next using three signals:
1. **Learnability `p(1 − p)`:** Highest when the agent succeeds ~50% of the time—near `0` for states that are already mastered (`p ≈ 1`) or currently impossible (`p ≈ 0`).
2. **MaxMC Value Regret:** Compares the critic's predicted value against the best Monte Carlo return actually observed from that cell, highlighting spots where occasional lucky trajectories prove a better line exists.
3. **Staleness:** Decays priority boosts slowly (`pool_staleness = 0.3`) so mastered earlier worlds keep getting refreshed and never suffer catastrophic forgetting.

![PLR Curriculum and Flagpole Credit Assignment](docs/scene1_plr_t19.0.png)

In addition, **`reward_on_exit = 1` + situational `exit_reward`** fixes naive flagpole credit assignment—making sure underground exits, warp pipes (`1-2`, `4-2`), and castle bridges (`8-4` maze) register proper transitions instead of letting safe early deaths or wrong pipes dominate value estimates. All 6 SMB1 sub-area transition pairs and the `8-4` castle loop coordinate are built directly into `mario_sim.h` (`smb_setup_teacher`), so **no external `.fm2` movie file is required**.

### 4. Archive Cells & Maze Splitting
Static `256 px` wide buckets lump easy straightaways together with lethal jumps or castle maze forks (`4-4`, `7-4`, `8-4`). During Stage 1, adaptive quadtree splitting (`pool_archive_adaptive = 1`, `|z| ≥ 3.0` split / `|z| < 1` merge) plus `ad_stuck` splits (`pool_archive_stuck_attempts = 60–200`) automatically zoom down to `32 × 32 px` (`max_level = 3`) or `8 × 8 px` (`max_level = 5`) around stuck spots; in Warpless Stage 2, pinning fixed `32 × 32 px` squares (`pool_archive_min_level = 3`) gives the cleanest final consistency and record run (`19m 54.7s`).

![Adaptive Quadtree Split on World 4-4 Castle Maze](docs/scene2_cells_t10.5.png)

### 5. Go-Explore Bursts + GPU RND + Glitch Discovery
- **GPU Random Network Distillation (`train.icm = 2` in [`src/icm.cu`](src/icm.cu)):** Consumes the same `7,371` expanded semantic features with a separate intrinsic value head (`icm_normalize = 1`, `icm_scale = 0.25–0.3`, update fraction `icm_keep = 0.0078125`). *(Note: `icm = 1` is legacy Pathak ICM and unused; only `icm = 2` or `0` is active.)*
- **Go-Explore Sticky Bursts (`pool_explore = 1`):** Injects structured macro-action bursts (`pool_explore_hold = 10` for crouch-jump ceiling clips in Minus World) from frontier archive cells.
- **Glitch Reward Filter (`glitch_pay = 20.0` in [`game.h`](ocean/mario_sim/game.h)):** Rewards genuine World `-1` (`1-2` wall-clip) entries while rejecting false warp-zone shortcuts (`wrong_mw_exit`).

![World 4-2 Exploration Breakthrough: RND vs Go-Explore Bursts](docs/chart_rnd_vs_burst.png)

### 6. Two-Stage Speedrun Polish (`pool_continue`)
Once Stage 1 builds full route coverage, **Stage 2**:
1. Turns off exploration noise (`train.icm = 0`, `pool_explore = 0` for Warpless and Any%).
2. Enables **cross-level continuations** (`pool_continue = 1`, `pool_continue_share = 0.75`) so the `MinGRU` sees seamless transitions across worlds (`1-1 → 1-2 → ... → 8-4`).
3. Adds frame-time pressure (`time_bonus` / `time_target_frames`) and lowers learning rate (`0.00025`) to compress trajectories into speedruns.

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
