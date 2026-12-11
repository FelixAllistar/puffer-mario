# Configuration & Flags Reference

All three verified presets live as standalone `.ini` files beside the default [`config/mario_sim.ini`](config/mario_sim.ini). Legacy ablation flags, Pathak ICM, and old test harnesses are archived on the `ablations` branch so `main` stays clean and close to upstream PufferLib 5.0.

---

## 1. The 4 Config Files & Two-Stage Scripts

| File | Role | Run Directly |
|---|---|---|
| [`config/mario_sim.ini`](config/mario_sim.ini) | Default config loaded when no `--config` flag is passed | `OMP_NUM_THREADS=28 ./puffer train` |
| [`config/warpless_32.ini`](config/warpless_32.ini) | **32-level True Warpless** (`1-1` → `8-4`, 0 warps), Stage 1 | `OMP_NUM_THREADS=28 ./puffer train --config config/warpless_32.ini` |
| [`config/any_percent.ini`](config/any_percent.ini) | **Any% Speedrun** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1..8-4`), Stage 1 | `OMP_NUM_THREADS=24 ./puffer train --config config/any_percent.ini` |
| [`config/minus_world.ini`](config/minus_world.ini) | **New-Game Minus World** (`1-1 → 1-2` clip → World `-1`), Stage 1 | `OMP_NUM_THREADS=24 ./puffer train --config config/minus_world.ini` |

### Loading order
1. `./puffer` loads `config/default.ini` (`[base]`, `[vec]`, `[policy]`, `[train]`).
2. Next, it loads `--config FILE.ini` if provided (otherwise `config/mario_sim.ini`).
3. Any `--section.key=value` CLI flags override keys in memory, and the final merged config is written to `logs/mario_sim/<run_id>.ini`.

[`recipes/warpless_32.sh`](recipes/warpless_32.sh), [`recipes/any_percent.sh`](recipes/any_percent.sh), and [`recipes/minus_world.sh`](recipes/minus_world.sh) run Stage 1 using the matching `.ini` preset, grab the final Stage 1 checkpoint, and launch Stage 2 (`pool_continue = 1`, `time_bonus`, and `pool_generate* = 0`).

---

## 2. Side-by-Side Comparison of the 3 Presets

| Knob | Warpless (`warpless_32.ini`) | Any% (`any_percent.ini`) | Minus World (`minus_world.ini`) |
|---|---|---|---|
| `game.obs_strict` | `1` | `1` | `1` |
| `game.pool_stages` | `0` (all 32) | `4026544131` (8 levels) | `3` (`1-1`, `1-2`) |
| `game.pool_flag_clear` | `1` (flag touch) | `0` (wait pipe/warp) | `0` (wait pipe/clip) |
| `game.warp_pay` | `0` | `1` (pay warps) | `0` |
| `game.glitch_pay` | `0` | `0` | `20.0` (World `-1`) |
| `game.pool_archive_min_level` / `max_level` | `3` / `3` (fixed `32×32 px`) | `0` / `5` (`256→8 px`) | `0` / `5` (`256→8 px`) |
| `game.pool_archive_stuck_attempts` | `0` (or `200` if adaptive) | `150` | `60` |
| `game.pool_explore` / `hold` | `0` / `20` | `1` / `20` | `1` / `10` |
| `game.pool_generate_forms` | `0.25` | `0` | `1` (Stg 1) → `0` (Stg 2) |
| `game.checkpoint_reward` | `0.01676` | `0.02946` (`4-2` capped `0.005`) | `0.008` |
| `game.exit_reward` | `0.6485` | `0.5828` | `0` |
| `train.rnd` / `rnd_scale` | `0` (off) | `1` (`0.25`) → `0` (Stg 2) | `1` (`0.30`) → `1` (`0.25`) |
| `train.total_timesteps` | `4B` → `1B` | `1B` → `350M` | `1B` → `500M` |

---

## 3. Common Overrides

- **Small GPU (3–8 GB VRAM) or fewer CPU cores:**
  ```sh
  OMP_NUM_THREADS=8 ./puffer train --config config/warpless_32.ini \
      --vec.num_threads=8 --vec.total_agents=1024 --train.minibatch_size=2048
  ```
  Rules: `OMP_NUM_THREADS == vec.num_threads`, `vec.num_threads % vec.num_buffers == 0` (`num_buffers = 4`), and `total_agents * horizon >= minibatch_size`.

- **Train a single level (`stage = (world - 1) * 4 + (level - 1)`):**
  Set `--game.pool_stage=31 --game.pool_stages=0` (for `8-4`).

- **Train a custom subset (`pool_stages` bitmask):**
  ```sh
  python3 -c 'print(sum(1<<((w-1)*4+(l-1)) for w,l in [(1,1),(1,2),(4,1),(4,2),(8,1),(8,2),(8,3),(8,4)]))'
  # -> 4026544131 (Any% mask)
  ```

- **Adaptive quadtree cells on Warpless instead of fixed `sq32`:**
  Pass `--game.pool_archive_min_level=0 --game.pool_archive_stuck_attempts=200`.
- **Fixed `32 × 32 px` grid (`sq32`) on Any% / Minus World:**
  Pass `--game.pool_archive_min_level=3 --game.pool_archive_max_level=3 --game.pool_archive_stuck_attempts=0`.

- **Run Stage 2 speedrun polish from any checkpoint:**
  Pass `--base.load_model_path=checkpoints/.../CKPT.bin`, enable `--game.pool_continue=1 --game.pool_continue_share=0.75`, set `--game.pool_generate=0 --game.pool_generate_forms=0 --game.pool_generate_halfway=0`, raise `--game.time_bonus`, and set `--game.pool_explore=0 --train.rnd=0`.

---

## 4. Active Knobs Explained

### Vectors, Model & Checkpoints (`[base]`, `[vec]`, `[policy]`, `[train]`)
- `base.run_id`, `base.seed`, `env.seed`: Run folder under `checkpoints/mario_sim/` & `logs/mario_sim/` plus RNG seeds.
- `base.checkpoint_interval`: Epochs between saved `.bin` checkpoints (`4096 * 128 = 524,288` steps/epoch; `477` ≈ every `250M` steps).
- `vec.total_agents`, `vec.num_threads`: Parallel CPU actors and OpenMP threads (`num_threads == OMP_NUM_THREADS`, multiple of `4`).
- `policy.hidden_size`, `policy.num_layers`: `MinGRU` trunk width and depth (`256 × 2`).
- `train.reward_clip`: Symmetric reward clamp before GAE (`0` disables clamping so speed bonuses and `glitch_pay` pass through uncapped).
- `train.rnd` (`0` off, `1` on): GPU Random Network Distillation (`src/rnd.cu`) with a separate intrinsic value head (`rnd_scale`, `rnd_keep`, `rnd_gamma`, `rnd_normalize`, `rnd_episodic`).

### Observation & Simulator (`[game]`)
- `obs_strict` (`1`): Zero-leak real-NES view (hides RAM clocks/timers/collision bits and remaps visually identical hidden tiles). Keep `1` and pass `SIM2ROM_OBS_STRICT=1` to `sim2rom`.
- `obs_hide` (`1`), `obs_velocity` (`1`): Hide frame parity/interval timer and compute velocity across `frame_skip` frames.
- `frame_skip` (`1..8`): NES frames per decision (`4` = `15 Hz`; `1` = native `60 Hz`).

### Rewards (`[game]`)
- `clear_reward` (`1`), `reward_on_exit` (`1`): Completion reward paid on level exit / castle axe.
- `checkpoint_reward` / `checkpoint_distance`: Reward per `128 px` of new frontier progress.
- `exit_reward`: Forward sub-area transition bonus (`1-2`, `2-2`, `4-2`, `7-2`, `8-4`).
- `warp_pay` (`0` Warpless, `1` Any%): Pays skipped levels when taking a warp zone.
- `glitch_pay` (`0` or `20.0`): Rewards entering an invalid world index (Minus World `36-1`); normal `1-2` exits are rejected as `wrong_mw_exit`.
- `time_bonus`, `time_target_frames`: Fast-clear speed bonus (`6.0–10.0` in Stage 2).

### Frontier Archive, 3-Tier PLR & Exploration (`[game]`)
- `pool` (`1`), `pool_archive` (`1`), `pool_blocks` (`4`), `pool_regret` (`1`), `pool_learnability` (`0`): Three-tier sampler (level failure weight with `pool_line_floor` → SFL `p(1-p)` start-vs-archive split with `pool_line_start_min` → MaxMC regret + `pool_staleness = 0.3`).
- `pool_flag_clear` (`1` Warpless, `0` Any%/Minus World): Whether training episodes end at flagpole touch or wait through pipe transitions.
- `pool_continue` (`0`/`1`), `pool_continue_share` (`0.75`): Stage 2 continuous cross-level play (requires `pool_generate* = 0`).
- `pool_archive_adaptive` (`1`), `pool_archive_max_level` (`3` = `32×32`, `5` = `8×8`), `pool_archive_min_level`, `pool_archive_stuck_attempts` (`60–200`): Adaptive quadtree bounds and stuck-cell split threshold.
- `pool_explore` (`0`/`1`), `pool_jitter` (`160`), `pool_explore_hold` (`10–20`): Go-Explore random macro-action bursts from frontier cells.
- `pool_generate`, `pool_generate_forms`, `pool_generate_halfway`: Randomized clean level starts matching real NES RNG/timer phases.
