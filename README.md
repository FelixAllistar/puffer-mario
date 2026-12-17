# Puffer Mario

Zero-demo RL for Super Mario Bros. (SMB1) across full 32-level Warpless, Any%, and New-Game Minus World, verified frame-for-frame on QuickNES.

> [!NOTE]
> **Built on [PufferLib](https://github.com/PufferAI/PufferLib) by Joseph Suarez and PufferAI.**  
> `main` stays close to upstream PufferLib 5.0 with RND (`train.rnd = 1`) and the three verified presets below. Older ablations (legacy Pathak ICM, FPG/backward-curriculum code, experimental CUDA sim, and test harnesses) are preserved on the [`ablations`](../../tree/ablations) branch.  
> Hypers are no longer optimized.
> Code has been partially de-slopped, but its best if you dont look at it <.<
> still rewriting everything here
> if youre new https://x.com/jsuarez/status/1943692998975402064

*(Dense implementation notes, tensor offsets, masked RAM bytes, and dev rules live in [`CLANKERS.md`](CLANKERS.md); config knobs live in [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md).)*

---

## Verified Real-NES Benchmarks (`sim2rom` / QuickNES)

Full games, Real ROM
| Category | Verified Result | Deathless | Fastest Clear | Mismatches | Config / Script |
|---|---|---|---|---|---|
| **32-Level Warpless** (`1-1` → `8-4`) | **118 / 128 (92.2%)** | 67 / 128 (52.3%) | **19m 54.7s** | 0 | [`warpless_32.ini`](config/warpless_32.ini) / [`warpless_32.sh`](recipes/warpless_32.sh) |
| **Any%** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1..8-4`) | **127 / 128 (99.2%)** | 95 / 128 (74.2%) | **5m 34.6s** (med 5m 39.9s) | 0 | [`any_percent.ini`](config/any_percent.ini) / [`any_percent.sh`](recipes/any_percent.sh) |
| **New-Game Minus World** (`1-1 → 1-2` wall-clip) | **64 / 64 (100.0%)** | 63 / 64 (98.4%) | **1m 12.1s** | 0 | [`minus_world.ini`](config/minus_world.ini) / [`minus_world.sh`](recipes/minus_world.sh) |

---

## How It Works

### 1. Faithful-but-Slow Recompiler
`setup.sh` statically translates `smb1.nes` and `smbdis.asm` into C++ (`ocean/mario_sim/`) so simulation physics and RAM quirks match QuickNES bit-for-bit. I thought this might lead to new glitches, or ... idk something? But millions of marios found nothin, so this was largely a waste and you may want to consider chopping it up more for better parallelization or use the FDS version? 

### 2. What the Agent Sees & Model Architecture
The policy reads a zero-leak structured view of the NES frame (`obs_strict = 1`, `1,461` raw floats) through three small encoders merged into a 2-layer `256`-wide `MinGRU` ([Feng et al., 2024](https://arxiv.org/abs/2410.01201)):

![What the Policy Sees on a Real NES Frame](docs/obs_what_it_sees.png)

- **Visible tiles (2-layer CNN or CNN-free Factored 2D Spatial Mixer):** By default (`policy.mario_encoder = cnn`), the `17 × 13` grid of visible tiles expands on-GPU into 12 semantic channels, runs through two `3 × 3` conv layers (`s=2`, then `s=1`), and projects `504 → 64`. Optionally (`policy.mario_encoder = spatial_mixer`, experimental), a general **Factored 2D Spatial Mixer** replaces the entire 3-branch encoder: embedding 258 tile IDs into 8 channels (`13 × 17 × 8`), applying a fused shared-memory row → column → channel mixer + residual (zero `im2col`, zero FP atomics), and concatenating `1,768` grid features with `64` player features, `4` positional features, and `12` nearest entities × `19` features (`2064 → 256` into `MinGRU`, `944,280` policy params at `256×2`, excluding RND). *(Note: CPU `sim2rom` in `policy.c` currently supports `cnn` and `spatial_mlp` checkpoints; `spatial_mixer` is GPU-trained / experimental.)*
- **Mario state (MLP):** `64` kinematic scalars (position, velocity, power-up size, posture, flagpole/vine offsets; `16` internal RAM timers zeroed) project `64 → 32`.
- **Active objects (shared MLP + DeepSet pool):** Up to `49` active slots (enemies, platforms, hammers, fireballs, power-ups; empty slots skipped) pass through a shared `95 → 32 → 32` MLP (`23` geometry/state floats + `72`-way one-hot type) and max/mean pool (`+ count/128`) into `65` features.
- **Recurrent trunk & outputs:** The concatenated `161`-d vector projects to `256` into a 2-layer `MinGRU`, which tracks velocity and castle maze turns across `frame_skip = 4` steps before outputting `64` NES actions and extrinsic value $V_{\text{ext}}(s)$. Under `obs_strict = 1`, internal RAM timers and invisible blocks (such as the `4-2` vine block) are masked out (`0` QuickNES mismatches; exact offsets live in [`CLANKERS.md`](CLANKERS.md)).

![Policy Encoder, MinGRU Trunk & Auxiliary RND](docs/encoder_architecture.png)

### 3. Why PufferLib First, Then Parallel Frontier Archives (3-Tier PLR)
Most older SMB1 RL work ran small agent counts and overfit to `1-1` or a handful of stages. Because PufferLib gives fast iteration speed, allows for larger agent counts, and PROTEIN being so good at optimizing during sweeps, **plain on-policy PPO with zero archive already solved 25 of 32 levels at >=7/8** (`197 / 256` across all 32 levels, 0 mismatches), plateauing at `0/8` only on 7 hard stages (`1-3`, `4-4`, `5-3`, `7-4`, `8-1`, `8-3`, `8-4`).

![Plain PufferLib PPO Sweep Across All 32 Levels](docs/ppo_sweep_32_matrix.png)

Since full games waste time and cause overfitting by reclearing early stages, the full game can be trained much faster in parallel, but then was very succecptible to finicky ratios. 

After some fiddlin', I've found this 3-tier approach to atleast work. 

1. **Pick a level:** Weight levels by their level-start failure rate (with a uniform floor so mastered levels stay fresh).
2. **Level start vs saved states:** Split practice within a level between fresh starts and archived states using SFL learnability $p(1 - p)$ ([Rutherford et al., 2024](https://arxiv.org/abs/2408.15099)), shifting back toward full starts as a level becomes winnable.
3. **Pick an archive cell:** Rank cells within the level using **MaxMC value regret** — best discounted return seen minus the critic's value ([Jiang et al., 2021](https://arxiv.org/abs/2110.02439); building on **PLR**, [Jiang et al., 2021](https://arxiv.org/abs/2010.03934)) — plus staleness. Per-cell learnability scoring is off (`pool_learnability = 0`).

| The Flagpole Exploitation Problem | The 3-Tier PLR Fix |
|---|---|
| ![PLR Without Regret: Flagpole Exploit](docs/scene1_plr_t19.0.png) | ![The Fix: 3-Tier PLR with MaxMC Regret](docs/scene1_plr_t33.0.png) |

`reward_on_exit = 1` and `exit_reward` prevent wrong-pipe shortcuts and credit sub-area transitions across `1-2`, `2-2`, `4-2`, `7-2`, and `8-4`. All transition pairs and the `8-4` maze loop point are built into `mario_sim.h`, so no external `.fm2` movie file is needed.

### 4. Adaptive Cells vs Fixed Grid, `ad_stuck`, & Open Problems
Adaptive quadtree cells (`pool_archive_adaptive = 1`) were built to keep that parallel archive small and avoid having to manually finetune it per-env: start with widest, here `256 px`, cells and only subdivide where quadrant win rates statistically diverge ($|z| \ge 3.0$), up to `32 × 32 px` (`max_level = 3`) or `8 × 8 px` (`max_level = 5`).

![Fixed 8x8 vs Fixed 32x32 vs Adaptive Quadtree on World 4-4](docs/fixed_vs_adaptive_cells.png)

| Dynamic Adaptive Quadtree Cells (`1-1` & `4-4`, Real 3B Archive) | The `ad_stuck` Dilemma (`8-4`, Real 3B Archive) |
|---|---|
| ![Dynamic Adaptive Quadtree Cells on 1-1 and 4-4](docs/scene2_cells_t10.5.png) | ![The ad_stuck Dilemma on World 8-4](docs/scene2_cells_t23.0.png) |

**What `ad_stuck` is — and why that stuck period hurts:**  
Quadrant $z$-splitting breaks when a cell is stuck near 0% clear rate everywhere (an unsolved castle maze or wall-clip). Because all quadrants fail equally, $|z| \approx 0$ and the cell freezes at `256 px` forever. `ad_stuck` (`pool_archive_stuck_attempts`) tries to break the deadlock by forcing a split after $N$ failed attempts when a level still fails $>95\%$.

But now I'm back to a minor form of the original problem: **during that stuck waiting period**: while grinding out failed attempts before `ad_stuck` fires, the policy is not sampling or splitting fluidly and **overfits to weird, brittle behavior** inside an unsplit box. Setting $N$ too low (`ad_stuck = 60` on Warpless: `0%`, `8,483` cells) shatters `8-4` before the agent solves it; setting $N$ high (`200`) leaves a stuck window where bad habits lock in. Hardcoded attempt counters (`200` for Warpless, `150` for Any%, `60` for Minus World) makes it just overall worse here for mario, until I find a good way to handle that. 

**Fixed vs adaptive results (and sweep caveat):**  
Hyperparameters were swept for fixed `32 × 32 px` (`sq32`), not re-swept per grid variant, and because SMB1 is built on a uniform `16 px` tile grid, one fixed scale fits the whole game well:
- **Fixed `32 × 32 px` (`sq32`):** **96.9%** (`62/64`, `6,602` cells) without time bonus; Stage 2 (`sq32 + FT`) hit the **`19m 54.7s`** (`118/128 = 92.2%`, `6,670` cells) record. This is the default in `config/warpless_32.ini`.
- **Fixed `8 × 8 px` (`sq8`):** **96.1%** (`123/128`, `26,775` cells — `4.1×` larger archive).
- **Adaptive (`adss`, `ad_stuck = 200`):** **86.7%** Stage 1 (`7,220` cells) → **91.4%** (`56.3%` deathless, `20m 01.3s`, `7,234` cells) after Stage 2.
- On Any% (**99.2%**, `ad_stuck = 150`) and Minus World (**100%**, `ad_stuck = 60`), adaptive cells worked cleanly, while `sq32` was never cleanly re-run there.

**Open problem — replacing hardcoded `ad_stuck`:**
- **Fluid RND / critic triggers instead of attempt timers:** Trigger splits when RND prediction variance, action disagreement, or quadrant critic spread (`pool_archive_split_rule = 1`) indicates distinct states inside a cell, rather than waiting out a fixed death count.
- **Re-sweep adaptive vs fixed cleanly across Any% and Minus World** so each piece is compared on equal footing.

### 5. Exploration Bursts, RND & Glitches
Warpless runs cleanly with exploration bonuses off (`train.rnd = 0`, `pool_explore = 0`). Any% (`4-2` hidden ceiling vine) and Minus World (`1-2` crouch-jump wall-clip) enable two Stage 1 exploration tools:
- **RND (`train.rnd = 1`):** [Random Network Distillation](https://arxiv.org/abs/1810.12894) (Burda et al., 2018) with a separate intrinsic value head (`src/rnd.cu`) rewards novel states during Stage 1.
- **Go-Explore sticky bursts (`pool_explore = 1`):** [Go-Explore](https://arxiv.org/abs/2004.12919)-style macro-action bursts from frontier archive cells help reach hidden vines (`4-2`) and wall-clips (`1-2`).
- **Glitch filter (`glitch_pay`):** Rewards Minus World entries from `1-2` while blocking normal exits so the policy cannot farm ordinary clears.

![How Go-Explore Sticky Bursts + RND Discover Hidden Routes (Real QuickNES Footage)](docs/rnd_burst_explainer.gif)

*Caveat on the `4-2` ablation above: it tested `Pure Sparse` (`0/64`), `Burst Only` (`0/192`), and `Burst + RND` (`128/192`, `885K` warps), **not `RND Only` (`rnd = 1, burst = 0`)**. We know RND is required on top of bursts, not whether bursts are required on top of RND.*

### 6. Two-Stage Speedrun Polish
Once Stage 1 learns full-route survival and glitch mechanics across all target levels, **Stage 2** turns off exploration bonuses (`train.rnd = 0`, `pool_explore = 0`), enables cross-level continuations (`pool_continue = 1`, `pool_continue_share = 0.75`) so the `MinGRU` sees seamless world transitions, and raises `time_bonus` to compress runs into speedruns.

This could be eliminated with another sweep, better rewards, and an understanding of SMB1 speedruns but its a cheap way to avoid all of that for now.

---

## What Was Tested vs What Still Needs Testing

| Question / Setup | Warpless (`1-1 → 8-4`) | Any% (`8 levels`) | Minus World (`1-2 clip`) | `4-2 → 8-1` Isolated |
|---|---|---|---|---|
| **Plain PufferLib PPO (no archive)** | `197/256` (`25/32` at >=7/8; 7 levels `0/8`) | — | — | — |
| **Fixed `sq32` grid** | **96.9%** (`6,602` cells) · Record `19m 54.7s` (`92.2%`) | *Not completed (stopped over mask typo)* | *Not tested* | — |
| **Adaptive `adss` + `ad_stuck`** | `86.7%` → **`91.4%`** w/ Stg2 (`7,234` cells; `ad_stuck=60` `0%`) | **`99.2%`** (`127/128`, `ad_stuck=150`) | **`100%`** (`64/64`, `ad_stuck=60`) | — |
| **`Burst + RND`** | Off (`rnd=0, explore=0`) | Enabled (`8/8` Stage 1) | Enabled (`1-2` clip) | **`128/192`** (`885K` warps) |
| **`Burst Only` (no RND)** | — | — | — | `0/192` (`133K` warps) |
| **`RND Only` (no bursts)** | *Not tested cleanly* | *Not tested* | *Not tested* | *Not tested* |
| **Critic / RND-driven `ad_stuck`** | *Open problem* | *Open problem* | *Open problem* | *Open problem* |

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
This checks SHA-256 hashes, downloads `raylib-5.5_linux_amd64` if needed, builds QuickNES (`ocean/retro`), translates your ROM into C++ (`ocean/mario_sim`), builds the level-start bank and `sim2rom`, and compiles `./puffer` via [`build.sh`](build.sh).

### 3. Train a Speedrunner (Saved Preset Configs or Two-Stage Scripts)

All three verified presets are saved as standalone, human-editable `.ini` files alongside the live default [`config/mario_sim.ini`](config/mario_sim.ini). See [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md) for what every knob controls and how to scale down for smaller GPUs.

| Category | Saved `.ini` Preset | Two-Stage Script | Direct Stage 1 Command |
|---|---|---|---|
| **32-Level Warpless** | [`config/warpless_32.ini`](config/warpless_32.ini) | [`recipes/warpless_32.sh`](recipes/warpless_32.sh) | `OMP_NUM_THREADS=28 ./puffer train --config config/warpless_32.ini` |
| **Any% Speedrun** | [`config/any_percent.ini`](config/any_percent.ini) | [`recipes/any_percent.sh`](recipes/any_percent.sh) | `OMP_NUM_THREADS=24 ./puffer train --config config/any_percent.ini` |
| **Minus World** | [`config/minus_world.ini`](config/minus_world.ini) | [`recipes/minus_world.sh`](recipes/minus_world.sh) | `OMP_NUM_THREADS=24 ./puffer train --config config/minus_world.ini` |
| **Any% Spatial Mixer (`v8` Sweep)** | [`config/any_percent_mixer_climb.ini`](config/any_percent_mixer_climb.ini) | — | `OMP_NUM_THREADS=12 ./puffer sweep --config config/any_percent_mixer_climb.ini` *(add `--sweep.gpus=1` on a single GPU)* |
| **Live Default Config** | [`config/mario_sim.ini`](config/mario_sim.ini) | — | `OMP_NUM_THREADS=28 ./puffer train` |

### Recent Engine & Curriculum Upgrades (`v8-mixer-sweep`)
- **Factored 2D Spatial Mixer (`policy.mario_encoder = spatial_mixer`):** General `H×W×C` CNN-free grid mixer block (fused shared-memory row/col/channel mixing, zero `im2col`, zero FP atomics; FP32 gradcheck max rel error `1.47e-4` across 64 probes, CUDA-graph BF16 bit-identical; `944,280` policy params at `256×2`).
- **`v8` Concurrent-Slot Auto-School (`game.pool_share = -1`, `pool_max_steps = 0`):** Automatic concurrent practice slot cap computed as a global integer budget (`floor(total_agents * min(1, M) / 3)` distributed across buffers with remainder, from normal-game failure mass `M`), removing hardcoded practice share ratios while keeping `pool = 0` bit-identical.
- **CUDA-Graph-Safe Transpose-Shuffle (`train.shuffle_agents = 1`):** Permutes whole trajectories and initial recurrent states across PPO minibatches (with matching RND filter permutation `filt[perm[r]]`).
- **Fast Graph-Safe RND & Protein Sweep Fixes:** Compaction + fused obs whitening in `src/rnd.cu`, shaping-independent `speedrun_score` (`game_pixels/25000 + win_rate + 0.5*speed_bonus`, emitted only when normal games complete), and V2 resumable Protein sweeps with wired `early_stop_quantile` and actual step-point `downsample` curves.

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
# Export the zero-leak observation mode used during training:
export SIM2ROM_OBS_HIDE=1 SIM2ROM_OBS_VELOCITY=1 SIM2ROM_OBS_STRICT=1

# 1,024-episode 32-level sweep eval
python3 ocean/mario_sim/sweep_worker.py --eval config/warpless_32.ini checkpoints/mario_sim/<run_id>/<ckpt>.bin eval_out/

# Direct QuickNES evaluation into output directory `eval_out/new_game/` (64 full-game runs)
build/mario_sim/fpg/sim2rom checkpoints/mario_sim/<run_id>/<ckpt>.bin config/warpless_32.ini eval_out/new_game 64 137 0 new-game 0 game
```

Render full QuickNES gameplay video (with NES audio) directly to MP4:
```sh
make -f ocean/mario_sim/fpg.mk build/mario_sim/fpg/sim2rom_video
build/mario_sim/fpg/sim2rom_video checkpoints/mario_sim/<run_id>/<ckpt>.bin config/warpless_32.ini run.mp4 137 new-game 0 game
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
| [`ocean/mario_sim/`](ocean/mario_sim/) | 6502 static translator, environment, archive/PLR teacher, RND feature extraction, `sim2rom` evaluators |
| [`ocean/retro/`](ocean/retro/) | QuickNES emulator core (LGPL-2.1) and NES validation helpers |
| [`src/`](src/) | Upstream-aligned PufferLib 5.0 C/CUDA trainer (PPO, Protein sweeps, `src/rnd.cu` RND) |
| [`config/`](config/) | Live [`mario_sim.ini`](config/mario_sim.ini), [`default.ini`](config/default.ini), and presets [`warpless_32.ini`](config/warpless_32.ini), [`any_percent.ini`](config/any_percent.ini), [`minus_world.ini`](config/minus_world.ini) |
| [`CLANKERS.md`](CLANKERS.md) | Developer & coding-agent reference (encoder offsets, RAM masks, curriculum internals, verification checklist) |
| [`CONFIG_REFERENCE.md`](CONFIG_REFERENCE.md) | Guide to active knobs, category diffs, and GPU scaling |
| [`recipes/`](recipes/) | Two-stage training scripts (`warpless_32.sh`, `any_percent.sh`, `minus_world.sh`) |
| [`docs/`](docs/) | Diagrams and charts |
| [`video/`](video/) | Multi-attempt NES ghost overlay capture and MP4 compositor |

*(Archived ablations — legacy Pathak ICM, FPG/backward-curriculum tools, experimental CUDA simulator, and historical test harnesses — live on the [`ablations`](../../tree/ablations) branch.)*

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
