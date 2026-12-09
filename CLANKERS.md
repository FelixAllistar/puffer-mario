# CLANKERS.md — Developer & Agent Architecture Notes

Detailed implementation specifics, observation layouts, curriculum internals, and operational invariants live here so `README.md` stays short and readable.

---

## 1. Repository & Build Rules

- **User-supplied inputs (never committed, verified by SHA-256 in `setup.sh`):**
  - `inputs/smb1.nes`: `0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea`
  - `inputs/smbdis.asm`: `e5c17c42783f430029ab90aa37c73d51c2c320898e533b3ff196dad38c50ae42`
  - No `.fm2` TAS movie or `practice/bank.bin` is needed; `mario_sim.h` embeds SMB1's 6 sub-area transition pairs and `8-4` maze loop point directly.
- **Generated build artifacts (git-ignored under `build/`):**
  - `setup.sh` builds QuickNES (`build/retro/libquicknes.a`), translates `smb1.nes` + `smbdis.asm` to native C++/CUDA (`build/mario_sim/runtime/`), generates the 32-level bank (`build/mario_sim/runtime/generated/bank.bin`), compiles `build/mario_sim/fpg/sim2rom`, and invokes `./build.sh` to compile `./puffer`.
  - Keep `./build.sh` CUDA-13 safe (`-Xlinker=` syntax for linker flags passed through `nvcc`).
- **Config loading (`src/ini.h` → `puf_ini_load_env`):**
  - Loads `config/default.ini`, then `--config FILE.ini` if provided (otherwise `config/mario_sim.ini`), then applies `--section.key=value` CLI flags.
  - All 3 category presets (`config/warpless_32.ini`, `config/any_percent.ini`, `config/minus_world.ini`) are self-contained Stage 1 configs used directly by `recipes/*.sh`.
  - **Do not include `[fpg]` in shipped `.ini` files or require `game.practice_loop_terminal` / `game.practice_loop_penalty`** (both removed; `mario_sim.h` explicitly throws if they appear).

---

## 2. Core C++ / CUDA Architecture

| File | Responsibility |
|---|---|
| `ocean/mario_sim/mario_sim.h` | Env lifecycle, archive/PLR teacher (`smb_pool_lines`), built-in route table, adaptive quadtree splits/merges, checkpoint state save/load |
| `ocean/mario_sim/game.h` | Episode completion, progress frontier checkpoints, `wrong_mw_exit` / `wrong_any_exit` filters, `warp_pay`, `glitch_pay` |
| `ocean/mario_sim/observation.h` | Raw observation extractor (`fpt_observe`) and `obs_strict` masking (`fpt_tile_seen`, `fpt_observe_strict`) |
| `ocean/mario_sim/policy_shape.h` | Fixed tensor shapes, semantic terrain feature channels (`fpt_terrain_feature`), conv dimensions, entity slot offsets |
| `ocean/mario_sim/encoder.cu` | CUDA forward/backward for terrain CNN, player MLP, compacted entity DeepSet MLP + max/mean pool |
| `ocean/mario_sim/policy.c` | Standalone FP32 CPU evaluator using `encoder_cpu.h` + `MinGRU` + `Linear(hidden, 65)` |
| `ocean/mario_sim/icm_features.cu` | CUDA kernel flattening `1,461` obs floats into `7,371` semantic inputs for `train.icm = 2` (GPU RND in `src/icm.cu`) |
| `ocean/mario_sim/sim2rom*.cpp` | Deterministic frame-for-frame QuickNES evaluator comparing simulator vs real 6502 emulator |

---

## 3. Observation & Encoder Internals

### Raw & Expanded Feature Dimensions (`policy_shape.h`, `icm_features.cu`)
- **Raw `FPT_OBS` vector (`1,461` floats):** `64` player + `221` terrain tile IDs (`17 × 13`) + `49 × 24` entity slots (`1,176`).
- **Expanded semantic features (`FPT_ICM_INPUTS = 7,371`):** `64` player + `2,652` terrain (`221 × 12`) + `4,655` entity (`49 × (23 geom + 72 one-hot type)`).

### 1. Player Branch (`64 → Linear → 32`)
- Reads signed `vx`, `vy + subpixel`, subpixel phase `(x & 15)/16, (y & 15)/16`, viewport-relative `x - left`, `anchor_y`, `grid_dx`, body size `(16|24|32)/32`, power-up/state flags, ground/duck/swim/climb states, scroll fraction, control hitbox `[4]`, and flagpole/vine/shaft offsets.
- **When `obs_strict = 1`:** `fpt_observe_strict` zeroes indices `2, 3, 4, 27, 28, 29, 30, 31, 38, 39, 42, 43, 44, 45, 46, 63` (including RAM frame parity `m[9] & 1` at `[44]` and interval timer `m[0x77f]` at `[45]`). Note `obs_more = 1` conflicts with `obs_strict = 1` (`mario_sim.h` throws if both are set).

### 2. Playfield Terrain Branch (`13 × 17 × 12 → 2× Conv → Linear → 64`)
- Reads visible `256 × 208 px` playfield below the `32 px` HUD from `$0500` buffers (`-2` offscreen, `-1` unparsed, `0` empty; HUD score/coins/world/timer are never included).
- **When `obs_strict = 1`:** `fpt_tile_seen` collapses visually indistinguishable tiles: `0x44` (blank under balance ropes), `0x5f` (hidden 1-up), and `0x60` (hidden beanstalk, e.g. `4-2`) map to `0x00` (empty); `0x47` (castle-wall brick) maps to `0x52` (breakable brick).
- Expands into `12` semantic channels: `known`, `visible non-coin/climb`, `solid`, `breakable/brick/?`, `pipe/ledge`, `climbable`, `vine/flagpole/axe`, `coin`, `jumpspring`, `pixel coverage`, `rel_dx`, `rel_dy`.
- Two ReLU conv layers: `Conv(3×3, stride=2, pad=1, 12→8) → 7×9×8` followed by `Conv(3×3, stride=1, pad=1, 8→8) → 7×9×8 = 504`, projected by `Linear(504 → 64)`.

### 3. Entity DeepSet Branch (`≤49 slots × [23 + Emb(72)] → Shared MLP → Max+Mean+Count → 65`)
- Slots: `0..35` (`6` enemy slots × `6` segments for 12-segment firebars & Bowser's 2 collision bodies), `36..44` hammers, `45..46` Mario fireballs, `47..48` bouncing blocks. Inactive/offscreen slots are zeroed and skipped by warp compaction (`fpt_entity_compact`).
- Geometric features: `type (1..71)`, `dx, dy, w, h, vx, vy, motion_known`, 8 `state_bits`, `direction`, `phase_x, phase_y, spin`, `active` (with `timer`, `interval`, `collision` zeroed under `obs_strict = 1`).
- Shared 2-layer `32→32` ReLU MLP aggregates via `Masked Max (32) + Mean (32) + active_count/128 (1) = 65`.

### 4. Trunk & Outputs (`161 → MinGRU(256×2) → 65`)
- Joins `[Terrain 64 | Player 32 | Entity 65] = 161` → `Linear(161 → 256) + ReLU` → 2-layer `256`-wide `MinGRU` → `Linear(256 → 65)` (`64` NES controller action logits + `1` extrinsic critic scalar `V(s)`).

---

## 4. Curriculum, Archive, and Built-In Routes (`mario_sim.h`)

- **Default shipped config behavior (`pool = 1`, `pool_archive = 1`, `pool_blocks = 4`, `pool_regret = 1`, `pool_learnability = 0`):**
  1. **Level weighting (`smb_pool_lines`):** Ranks stages `L` by level-start failure rate (`<16` attempts treated as `1.0`) mixed with uniform floor `pool_line_floor` (`0.1` / `0.15`).
  2. **Start vs Saved Cells split:** Within each active level line, splits probability between the level start and saved archive cells using SFL learnability `p(1 - p)` (`pool_line_start_min = 0.05`). Note `pool_learnability = 0` disables per-cell `p(1-p)` scoring!
  3. **Within-level cell priority (`teacher_plr_priorities`):** Uses **MaxMC regret** (`max_return_seen - V(start)`) ranked with `pool_rank_power = 1` + `pool_staleness = 0.3`.
- **Adaptive Quadtree Cells (`pool_archive_adaptive = 1`):** Subdivides `(area, x, y)` boxes (`256×256` at level 0) when quadrant returns diverge (`|z| >= 3.0`, ≥30 attempts) up to `max_level` (`3` = `32×32 px`, `5` = `8×8 px`), merges when uniform (`|z| < 1`), and triggers `ad_stuck` splits (`pool_archive_stuck_attempts`) when level-start failure exceeds `0.95` (`>=16` starts). Warpless Stage 2 sets `pool_archive_min_level = 3` (fixed `32×32` grid) for peak polish.
- **Built-in SMB1 route table (`practice_bank = none`):** Hardcodes the 6 sub-area pairs (`1-2:ac37->a690`, `2-2:ae47->a690`, `4-2:acda->a690`, `7-2:ae47->a690`, `8-4:a3fc->aec2`, `8-4:aec2->a3fc`) and `8-4:a3fc` loop threshold `x >= 1217`.
- **Stage 2 constraint:** Enabling `pool_continue = 1` requires `pool_generate = 0`, `pool_generate_forms = 0`, `pool_generate_halfway = 0`.
- **Minus World guard (`game.h`):** When `glitch_pay > 0`, ordinary `1-2` exits set `wrong_mw_exit` (cannot farm non-glitch `1-2` exits).

---

## 5. Evaluation & Local Smoke Testing

- Always export `obs` mode env vars matching training before calling `sim2rom` or `sweep_worker.py`:
  ```sh
  export SIM2ROM_OBS_HIDE=1 SIM2ROM_OBS_VELOCITY=1 SIM2ROM_OBS_STRICT=1
  build/mario_sim/fpg/sim2rom CKPT.bin config/warpless_32.ini eval_out/ 64 137 0 new-game 0 game
  ```
- Note `sim2rom` takes an output **directory**, requires `0 game` (or `0 clear`) for full-game/level scoring, and asserts `mismatches == 0`.
- For cheap local smoke tests on small GPUs (e.g., 3 GB VRAM):
  ```sh
  OMP_NUM_THREADS=4 ./puffer train --config config/warpless_32.ini \
      --base.run_id=smoke --vec.num_threads=4 --vec.total_agents=512 \
      --train.minibatch_size=2048 --train.total_timesteps=65536 --base.checkpoint_interval=1
  ```
- **Dead / Legacy parameters (do not spend time tuning):** `train.icm = 1` (use `2` for GPU RND or `0`), `env.mode = fpg`/`mixed`, `game.backward*`, non-archive `practice_*` weights (`practice_dense_*`, `practice_lp_*`, `practice_gate_*`), `pool_archive_survive`/`progress`/`height`.
