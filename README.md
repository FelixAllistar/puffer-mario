# Puffer Mario

Zero-demo RL for Super Mario Bros. across full 32-level Warpless, Any%, and New-Game Minus World, verified frame-for-frame on QuickNES.

> [!NOTE]
> **Built on [PufferLib](https://github.com/PufferAI/PufferLib) by Joseph Suarez and PufferAI.**  
> I had to mangle the beautiful, tradcoded core, but this should be adaptable into your own slopfork.  
> It is still a mess from all the ablations, but the scripts work.  
> Hypers are no longer optimized.

*(For implementation details, observation offsets, masked inputs, and internal invariants, see [`AGENTS.md`](AGENTS.md) and [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).)*

---

## Verified Real-NES Benchmarks (`sim2rom` / QuickNES)

Evaluated from New Game (`1-1`) inside an unmodified QuickNES 6502 emulator (`obs_strict = 1`, zero sim-to-NES mismatches).

| Category | Verified Result | Deathless | Fastest Clear | Mismatches | Config / Script |
|---|---|---|---|---|---|
| **32-Level Warpless** (`1-1` → `8-4`) | **118 / 128 (92.2%)** | 67 / 128 (52.3%) | **19m 54.7s** | 0 | [`warpless_32.ini`](config/warpless_32.ini) / [`warpless_32.sh`](recipes/warpless_32.sh) |
| **Any%** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1..8-4`) | **127 / 128 (99.2%)** | 95 / 128 (74.2%) | **5m 34.6s** (med 5m 39.9s) | 0 | [`any_percent.ini`](config/any_percent.ini) / [`any_percent.sh`](recipes/any_percent.sh) |
| **New-Game Minus World** (`1-1 → 1-2` wall-clip) | **64 / 64 (100.0%)** | 63 / 64 (98.4%) | **1m 12.1s** | 0 | [`minus_world.ini`](config/minus_world.ini) / [`minus_world.sh`](recipes/minus_world.sh) |

---

## How It Works

### 1. Faithful-but-Slow 6502 Recompiler
`setup.sh` statically translates `smb1.nes` and `smbdis.asm` into C++/CUDA (`ocean/mario_sim/`) so simulation physics and RAM edge cases match QuickNES bit-for-bit. Most fast NES ports optimize away hardware quirks, whereas this was originally built for glitch hunting against real 6502 behavior. That makes it much slower than a hand-written C Mario engine, and glitch hunting did not turn up any unknown SMB1 glitches — if you want raw RL throughput rather than bit-exact NES glitches, you should probably swap in a lighter environment.

### 2. What the Agent Sees & Model Architecture
Instead of rendering NES video frames, the environment passes a structured game state through three encoders into a 2-layer `256`-wide `MinGRU` ([Feng et al., 2024](https://arxiv.org/abs/2410.01201)):

![What the Policy Sees on a Real NES Frame](docs/obs_what_it_sees.png)

- **Visible tiles (CNN):** A small 2-layer CNN reads the `17 × 13` tile grid around Mario (ground, pipes, bricks, coins, vines).
- **Mario state (MLP):** A linear layer encodes Mario's position, speed, size, posture, and distances to nearby shafts or flagpoles.
- **Active objects (shared MLP + pooling):** Enemies, moving platforms, hammers, fireballs, and power-ups run through a shared per-object MLP and are max/mean pooled so any number of on-screen objects produces a fixed-size summary.
- **Recurrent trunk & outputs:** The three branches concatenate into the `MinGRU`, which carries timing and castle maze turns across `frame_skip = 4` decisions before predicting 64 NES controller combinations and a value estimate.
- **Zero-leak mode (`obs_strict = 1`):** Internal RAM clocks and hidden blocks (such as the `4-2` invisible beanstalk block) are masked out so the policy only sees what is visible on screen. Exact tensor shapes and masked byte indices are documented in [`AGENTS.md`](AGENTS.md).

![Policy Encoder & MinGRU Architecture](docs/encoder_architecture.png)

### 3. Three-Tier Curriculum (PLR, MaxMC Regret, & Learnability Split)
Rather than replaying `1-1` forever after every death, the trainer maintains an archive of reachable game states across levels and allocates practice in three steps:
1. **Pick a level:** Weight levels by their level-start failure rate (with a uniform floor so solved levels stay fresh).
2. **Level start vs saved states:** Split practice within that level between fresh starts and archived states using SFL learnability $p(1 - p)$ ([Rutherford et al., 2024](https://arxiv.org/abs/2408.15099)), shifting toward full runs as the level becomes winnable.
3. **Pick an archive cell:** Rank saved states inside the level using **MaxMC value regret** — the best discounted return seen from a cell minus the critic's predicted value ([Jiang et al., 2021](https://arxiv.org/abs/2110.02439); building on **PLR**, [Jiang et al., 2021](https://arxiv.org/abs/2010.03934)) — mixed with staleness. Per-cell learnability scoring is turned off (`pool_learnability = 0`).

![PLR Curriculum and Flagpole Credit Assignment](docs/scene1_plr_t19.0.png)

`reward_on_exit = 1` and situational `exit_reward` prevent early flagpole exploits and score pipe/maze transitions properly across `1-2`, `2-2`, `4-2`, `7-2`, and `8-4`. Those route pairs and the `8-4` castle loop coordinate are built directly into `mario_sim.h`, so no external `.fm2` movie file is required.

### 4. Archive Cells & Maze Splitting
Fixed `256 px` sections lump safe terrain together with lethal jumps or castle maze forks (`4-4`, `7-4`, `8-4`). During Stage 1, adaptive quadtree splitting (`pool_archive_adaptive = 1`, splitting when quadrant returns diverge) plus `ad_stuck` forced splits zoom down to `32 × 32 px` or `8 × 8 px` around hard spots; in Warpless Stage 2, pinning fixed `32 × 32 px` squares (`pool_archive_min_level = 3`) gives the cleanest final speed polish.

![Adaptive Quadtree Split on World 4-4 Castle Maze](docs/scene2_cells_t10.5.png)

### 5. Exploration Bursts, GPU RND & Glitches
- **GPU RND (`train.icm = 2`):** [Random Network Distillation](https://arxiv.org/abs/1810.12894) (Burda et al., 2018) with a separate intrinsic value head rewards novel states during Stage 1 exploration (`icm = 1` is legacy Pathak ICM and unused).
- **Go-Explore sticky bursts (`pool_explore = 1`):** [Go-Explore](https://arxiv.org/abs/2004.12919)-style macro-action bursts from frontier archive cells help reach hidden vines and crouch-jump ceiling clips.
- **Glitch filter (`glitch_pay`):** Rewards genuine Minus World entries from `1-2` while flagging normal exits so the policy cannot farm ordinary clears.

![World 4-2 Exploration Breakthrough: RND vs Go-Explore Bursts](docs/chart_rnd_vs_burst.png)

### 6. Two-Stage Speedrun Polish
Once Stage 1 learns full-route survival and glitch mechanics across all target levels, **Stage 2**:
1. Turns off exploration noise (`train.icm = 0`, `pool_explore = 0` for Warpless and Any%).
2. Enables cross-level continuations (`pool_continue = 1`, `pool_continue_share = 0.75`) so the `MinGRU` sees seamless transitions between worlds (`1-1 → 1-2 → ... → 8-4`).
3. Adds frame-time pressure (`time_bonus` / `time_target_frames`) and lowers learning rate (`0.00025`) to compress trajectories into true speedruns.

---

## Quick Start

### 1. Supply Your Own Game Inputs
Because this repository contains no copyrighted Nintendo binaries or disassemblies, place your own copies of these two files under `inputs/` (verified by SHA-256 in `setup.sh`):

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

All three verified presets are saved as standalone, human-editable `.ini` files alongside the live default [`config/mario_sim.ini`](config/mario_sim.ini). See [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md) for what every knob controls, GPU scaling, and which flags are legacy/unused.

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
| [`ocean/mario_sim/`](ocean/mario_sim/) | 6502 static translator, environment, archive/PLR teacher, `sim2rom` evaluators |
| [`ocean/retro/`](ocean/retro/) | QuickNES emulator core (LGPL-2.1) and NES validation helpers |
| [`src/`](src/) | PufferLib 5.0 C/CUDA trainer (PPO, Protein sweeps, GPU RND) |
| [`config/`](config/) | Live [`mario_sim.ini`](config/mario_sim.ini), [`default.ini`](config/default.ini), and presets [`warpless_32.ini`](config/warpless_32.ini), [`any_percent.ini`](config/any_percent.ini), [`minus_world.ini`](config/minus_world.ini) |
| [`AGENTS.md`](AGENTS.md) | Developer & coding-agent reference (encoder details, RAM masks, curriculum internals, test protocol) |
| [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md) | Guide to active knobs, category diffs, GPU scaling, and legacy flags |
| [`recipes/`](recipes/) | Two-stage training scripts (`warpless_32.sh`, `any_percent.sh`, `minus_world.sh`) |
| [`docs/`](docs/) | Architecture diagrams and charts |
| [`video/`](video/) | Multi-attempt NES ghost overlay capture and MP4 compositor |

---

## References

- **PufferLib:** Joseph Suarez et al., [github.com/PufferAI/PufferLib](https://github.com/PufferAI/PufferLib)
- **Prioritized Level Replay (PLR):** Jiang, Grefenstette, & Rocktäschel (2021), [arXiv:2010.03934](https://arxiv.org/abs/2010.03934)
- **Replay-Guided Adversarial Environment Design (MaxMC / Robust PLR):** Jiang et al. (2021), [arXiv:2110.02439](https://arxiv.org/abs/2110.02439)
- **Sampling for Learnability (SFL):** Rutherford et al. (2024), [arXiv:2408.15099](https://arxiv.org/abs/2408.15099)
- **Go-Explore:** Ecoffet et al. (2021), [arXiv:2004.12919](https://arxiv.org/abs/2004.12919)
- **Random Network Distillation (RND):** Burda et al. (2018), [arXiv:1810.12894](https://arxiv.org/abs/1810.12894)
- **MinGRU (*Were RNNs All We Needed?*):** Feng et al. (2024), [arXiv:2410.01201](https://arxiv.org/abs/2410.01201)

---

## Credits & Legal

- **PufferLib ([github.com/PufferAI/PufferLib](https://github.com/PufferAI/PufferLib)):** Created and led by **Joseph Suarez** and **PufferAI** (`LICENSE.PufferLib`).
- **Third-Party Components:** See [`THIRD_PARTY.md`](THIRD_PARTY.md) for QuickNES (LGPL-2.1), raylib (zlib), and `smbdis.asm` disassembly attribution.
- **License:** MIT ([`LICENSE`](LICENSE)), except QuickNES (`ocean/retro/nes_emu/`, LGPL-2.1). No Nintendo ROMs, disassemblies, TAS movies, or ROM-derived binaries ship in this repository; all generated outputs stay inside git-ignored `build/`.
