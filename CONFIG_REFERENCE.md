# Master Configuration & Flags Reference

If you feel overwhelmed by 100+ parameters in `.ini` files and shell scripts, start here. This guide separates **what actually runs and matters** from **legacy flags left over from older experiments**.

---

## 1. The 4 Saved Configs (Plus `recipes/`)

| File | Role | How to Run Directly |
|---|---|---|
| [`config/mario_sim.ini`](config/mario_sim.ini) | **Live default config** loaded whenever no `--config` flag is given | `OMP_NUM_THREADS=28 ./puffer train` |
| [`config/warpless_32.ini`](config/warpless_32.ini) | **32-level True Warpless** (`1-1` → `8-4`, 0 warps), Stage 1 | `OMP_NUM_THREADS=28 ./puffer train --config config/warpless_32.ini` |
| [`config/any_percent.ini`](config/any_percent.ini) | **Any% Speedrun** (`1-1 → 1-2 → 4-1 → 4-2 → 8-1..8-4`), Stage 1 | `OMP_NUM_THREADS=24 ./puffer train --config config/any_percent.ini` |
| [`config/minus_world.ini`](config/minus_world.ini) | **New-Game Minus World** (`1-1 → 1-2` clip → World `-1`), Stage 1 | `OMP_NUM_THREADS=24 ./puffer train --config config/minus_world.ini` |

### How loading works
1. `./puffer` always loads `config/default.ini` first (`[base]`, `[vec]`, `[policy]`, `[train]`).
2. Next, it loads `--config FILE.ini` if provided (otherwise [`config/mario_sim.ini`](config/mario_sim.ini)).
3. Finally, any `--section.key=value` flags on the command line override keys in memory, and the final merged config is saved to `logs/mario_sim/<run_id>.ini`.

[`recipes/warpless_32.sh`](recipes/warpless_32.sh), [`recipes/any_percent.sh`](recipes/any_percent.sh), and [`recipes/minus_world.sh`](recipes/minus_world.sh) simply auto-detect your thread count, run Stage 1 using the matching `.ini` file above, grab the final Stage 1 checkpoint, and launch **Stage 2** (which turns on `pool_continue = 1`, `time_bonus`, and turns off `pool_generate*` / Stage 1 exploration).

> **Why aren't older experimental worktrees mentioned here?**  
> Early prototypes (flagpole-glitch backwards curricula, random external practice banks, custom Protein sweeps) were built in private development worktrees (`*_patch.py`). Everything needed to reproduce all three public Mario results is unified into one C++/CUDA binary (`./puffer`) and these four `.ini` files—with **no `.fm2` TAS movie** and **no FPGA/FPG bank** needed.

---

## 2. Side-by-Side Comparison of the 3 Presets

| Knob | Live Base (`mario_sim.ini`) | Warpless (`warpless_32.ini`) | Any% (`any_percent.ini`) | Minus World (`minus_world.ini`) |
|---|---|---|---|---|
| `game.obs_strict` | `0` | `1` | `1` | `1` |
| `game.pool_stages` | `0` (all 32) | `0` (all 32) | `4026544131` (8 levels) | `3` (`1-1`, `1-2`) |
| `game.pool_flag_clear` | `1` (flag touch) | `1` (flag touch) | `0` (wait pipe/warp) | `0` (wait pipe/clip) |
| `game.warp_pay` | `0` | `0` | `1` (pay warps) | `0` |
| `game.glitch_pay` | `0` | `0` | `0` | `20.0` (World `-1`) |
| `game.pool_archive_max_level` | `3` (`32×32 px`) | `3` (`32×32 px`) | `5` (`8×8 px`) | `5` (`8×8 px`) |
| `game.pool_archive_stuck_attempts` | `0` (off) | `200` | `150` | `60` |
| `game.pool_explore` / `hold` | `0` / `20` | `1` / `20` | `1` / `20` | `1` / `10` |
| `game.pool_generate_forms` | `0.25` | `0.25` | `0` | `1` (Stage 1) → `0` (Stage 2) |
| `game.checkpoint_reward` | `0.01676` | `0.01676` | `0.02946` | `0.008` |
| `game.exit_reward` | `0.6485` | `0.6485` | `0.5828` | `0` |
| `train.icm` (**Note:** `2` = RND) | `0` (default) | `2` (scale `0.25`) → `0` (Stg 2) | `2` (scale `0.25`) → `0` (Stg 2) | `2` (`0.3`) → `2` (`0.25`) |
| `train.total_timesteps` | `2B` | `4B` → `1B` | `1B` → `350M` | `1B` → `500M` |

---

## 3. Practical Recipes ("I Just Want To...")

- **Fit on a small GPU (3–8 GB VRAM) or fewer CPU cores:**  
  Override threads and batch size cleanly on any config:
  ```sh
  OMP_NUM_THREADS=8 ./puffer train --config config/warpless_32.ini \
      --vec.num_threads=8 --vec.total_agents=1024 --train.minibatch_size=2048
  ```
  Rules: `OMP_NUM_THREADS == vec.num_threads`, `vec.num_threads % vec.num_buffers == 0` (`num_buffers = 4`), and `total_agents * horizon >= minibatch_size`.

- **Train a single level (e.g., `8-4` = stage `31`, `1-1` = stage `0`, `4-4` = stage `15`):**  
  Set `--game.pool_stage=31 --game.pool_stages=0` (`stage = (world - 1) * 4 + (level - 1)`).

- **Train a custom subset of levels (`pool_stages` bitmask):**  
  `pool_stage=-1` and set `pool_stages = sum(1 << ((world - 1)*4 + (level - 1)))`. Quick Python one-liner:
  ```sh
  python3 -c 'print(sum(1<<((w-1)*4+(l-1)) for w,l in [(1,1),(1,2),(4,1),(4,2),(8,1),(8,2),(8,3),(8,4)]))'
  # -> 4026544131 (Any% mask)
  ```

- **Run Stage 2 speedrun polish from any checkpoint:**  
  Pass `--base.load_model_path=checkpoints/.../CKPT.bin`, enable `--game.pool_continue=1 --game.pool_continue_share=0.75`, **must set `--game.pool_generate=0 --game.pool_generate_forms=0 --game.pool_generate_halfway=0`**, increase `--game.time_bonus`, and usually turn off `--game.pool_explore=0 --train.icm=0`.

- **Pause / Resume mid-run:**  
  Create an empty file `touch checkpoints/mario_sim/<run_id>/PAUSE` to make the trainer save optimizer+archive state cleanly and exit after the current epoch; resume with `--base.resume=1` and the exact same CLI flags.

---

## 4. Every Active Knob Explained (What You Can Turn On/Off)

### Hardware, Vectors & Checkpoints (`[base]`, `[vec]`, `[policy]`, `[train]`)
- `base.run_id`, `base.seed`, `env.seed`: Output folder name under `checkpoints/mario_sim/` & `logs/mario_sim/`, plus RNG seeds.
- `base.checkpoint_interval`: Epochs between saved `.bin` checkpoints (`1 epoch = total_agents * horizon` steps; with `4096 * 128 = 524,288` steps/epoch, `477` ≈ every `250M` steps).
- `vec.total_agents`: Parallel simulated actors (`4096` for 16–24 GB GPUs; `512–1024` for small GPUs).
- `vec.num_threads`: Worker threads (must equal `OMP_NUM_THREADS` and be a multiple of `vec.num_buffers = 4`).
- `policy.hidden_size`, `policy.num_layers`: GRU + MLP width/depth (`256 × 2` used across all verified runs; changing requires fresh weights).

### Observation & Simulator Physics (`[game]`)
- `obs_strict` (`0`/`1`): Zero-leak real-NES view (`1` hides internal RAM frame clocks/collision bits and merges visually identical tiles like `0x44`/`0x5f`/`0x60` and `0x47`/`0x52`). Keep `1` if transferring to QuickNES (`SIM2ROM_OBS_STRICT=1`).
- `obs_hide` (`0`/`1`), `obs_velocity` (`0`/`1`): Hide clock bits (`inputs 44–45`) and compute velocities across `frame_skip` frames. Keep both `1`.
- `obs_more` (`0`/`1`): Exposes speedrun-only memory bytes (`pipe dest`, `warp flag`, timer, flag sub-pixel). **Cannot be used with `obs_strict = 1`.**
- `frame_skip` (`1..8`): NES frames per policy action (`4` = `15 Hz` decisions).

### Reward Shaping (`[game]`)
- `clear_reward` (`1`), `reward_on_exit` (`1`): Reward on finishing a level (`1` = exit/axe countdown; `0` = flagpole touch).
- `checkpoint_reward` / `checkpoint_distance`: Reward per `128 px` new rightward frontier progress (only paid once per area frontier).
- `exit_reward`: Situational reward on forward pipe/room transitions (`1-2`, `2-2`, `4-2`, `7-2`, `8-4` maze) — prevents early flagpole-safe exploitation.
- `warp_pay` (`0..1`): Pays skipped levels when taking a warp zone (`0` for Warpless, `1` for Any%).
- `glitch_pay` (`0` or `20.0`): Rewards entering an invalid world index (Minus World `1-2` wall-clip). With `glitch_pay > 0`, ordinary `1-2` exits count as `wrong_mw_exit` so the policy cannot farm normal exits instead of clipping.
- `time_bonus`, `time_target_frames`: Bonus up to `time_bonus` for fast level clears (`0`–`0.056` in Stage 1; `6.0`–`10.0` at `600`–`1000` frames in Stage 2).
- `hit_penalty`, `death_penalty`: Optional penalty on taking damage/dying (`0` by default).

### 3-Tier PLR & Adaptive Archive (`[game]`)
- `pool` (`1`), `pool_archive` (`1`), `pool_archive_adaptive` (`1`): Core curriculum loop. Starts with the 32 built-in level roots (`practice_bank = none`), collects reachable states into adaptive `(area, x, y)` boxes, and prioritizes hard frontier cells.
- `pool_regret` (`1`): `1` = MaxMC regret (`best observed return - critic V(s)`), `0` = `|GAE advantage|`.
- `pool_blocks` (`4`), `pool_line_floor` (`0.1–0.15`), `pool_line_start_min` (`0.05`): Pick level line by start failure rate (with uniform floor), then split sampling between level starts (`p(1-p)` learnability) and archive cells.
- `pool_flag_clear` (`0`/`1`): `1` ends training episode immediately at flagpole touch (Warpless); `0` waits through underground/warp pipe transitions (needed for Any% & Minus World).
- `pool_continue` (`0`/`1`), `pool_continue_share` (`0.75`): Stage 2 only — plays across level transitions so the GRU learns full-game runs (`pool_generate*` must be `0` when enabled).
- `pool_archive_max_level` (`3` = `32×32 px`, `5` = `8×8 px`) & `pool_archive_min_level`: Quadtree precision bounds (setting `min == max` forces fixed grid squares).
- `pool_archive_stuck_attempts` (`0` off, `60–200`): Forces stuck cells to split so pixel-precise walls/mazes (`4-4`, `7-4`, `8-4`, `1-2` clip) unlock.
- `pool_archive_max_cells` (`65536`), `pool_archive_reuse` (`1`): Archive memory budget (~19 KB/cell) and slot recycling after merges.

### Exploration & Curiosity (`[game]`, `[train]`)
- `pool_explore` (`0`/`1`), `pool_jitter` (`160`), `pool_explore_hold` (`20` or `10`): Go-Explore random macro-action bursts from frontier cells (saved states keep pipes/sub-areas). Turn off (`0`) during Warpless/Any% Stage 2 polish.
- `pool_generate` (`0.125`), `pool_generate_forms` (`0..1`), `pool_generate_halfway` (`0.125`): Generates randomized RNG/timer/form starts using the game's own load routine. Must be `0` when `pool_continue = 1`.
- **`train.icm` (`0` off, `2` = GPU RND — ignore `1`):**  
  - **`train.icm = 2`** enables **GPU Random Network Distillation** (`src/icm.cu`) with its own value head, normalized by running return std (`icm_normalize = 1`). Used in all Stage 1 presets (`icm_scale = 0.25–0.3`, `icm_keep = 0.0078125`, `icm_gamma = 0.99`, `icm_episodic = 0`).
  - **`train.icm = 0`** turns curiosity off (use in Stage 2 speedrun polish or pure RL ablations).

---

## 5. Dead / Legacy / Confusing Flags (Ignore These)

You do **not** need to tune any of these — they only remain in `config/default.ini` or `config/mario_sim.ini` for parser or `sweep_worker.py` schema compatibility:

| Legacy Flag(s) | Why It Exists & Why to Ignore It |
|---|---|
| **`train.icm = 1`** (Pathak ICM) | Legacy forward/inverse curiosity model (`icm_beta`). Performs poorly on Mario; **use `train.icm = 2` (RND) or `0` (off)** instead. |
| **`[fpg]` & `env.mode = fpg` / `mixed`** | Older Flagpole-Glitch backwards curriculum. `./setup.sh` no longer generates `fpg/curriculum/bank.bin`. Kept as a minimal `[fpg]` stub only because `sweep_worker.py` reads `fpg.max_frames`. |
| **`game.practice_bank` != `none`** | Old external `.fm2` TAS movie practice bank (`build_practice_bank`). Unnecessary now that `mario_sim.h` embeds SMB1's 6 route transitions + `8-4` loop point directly. |
| **`practice_replay`, `practice_resume`, `practice_dense_*`, `practice_weight_*`, `practice_lp_*`, `practice_gate_*`** | Weights for the older non-archive practice bank teacher; **ignored** whenever `pool = 1` and `pool_archive = 1`. |
| **`pool_archive_survive`, `pool_archive_progress`, `pool_archive_height`** | Earlier non-adaptive archive filters; **explicitly ignored** when `pool_archive_adaptive = 1` (default). |
| **`game.backward*`** (`backward = 0`) | Experimental Go-Explore Phase 2 backward algorithm requiring an external Phase 1 demo JSONL. Always `0`. |
| **`[sweep]`, `[sweep.*]`, `[selfplay]`** | Internal Protein hyperparameter search & self-play engine scaffolding (`./puffer sweep`). Unused during normal `./puffer train`. |
