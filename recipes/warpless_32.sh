#!/bin/bash
# Full 32-level True Warpless (1-1 -> 8-4, 0 warps), 2-stage pipeline, strict zero-leak encoder.
# Verified real-NES result (seed 1073): 118/128 (92.2%), 67/128 (52.3%) deathless, best 19m 54.7s, 0 mismatches.
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-$(nproc)}
THREADS=$(( (THREADS / 4) * 4 ))
[ "$THREADS" -gt 28 ] && THREADS=28
[ "$THREADS" -lt 4 ] && THREADS=4
SEED=${SEED:-1073}
STEPS1=${STEPS1:-4000000000}
STEPS2=${STEPS2:-1000000000}
RUN1=${RUN1:-wl32_s1_s${SEED}}
RUN2=${RUN2:-wl32_s2_nowarp_s${SEED}}

echo "== Stage 1: ${STEPS1} steps from scratch (all 32 levels, PLR + adaptive ad_stuck + RND + Go-Explore bursts) =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS1" \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages=0 \
    --game.warp_pay=0 \
    --game.pool_archive_max_level=3 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_archive_stuck_attempts=200 \
    --game.pool_explore=1 \
    --train.icm=2 \
    --train.icm_normalize=1 \
    --train.icm_keep=0.0078125 \
    --train.icm_gamma=0.99 \
    --train.icm_episodic=0 \
    --train.icm_scale=0.25

CKPT1=$(ls checkpoints/mario_sim/"$RUN1"/*.bin | sort | tail -n 1)
echo "== Stage 2: ${STEPS2} steps continuous No-Warp speedrun polish from $CKPT1 =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN2" \
    --base.load_model_path="$CKPT1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS2" \
    --base.checkpoint_interval=500 \
    --train.learning_rate=0.00025 \
    --train.ent_coef=0.00012 \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages=0 \
    --game.pool_archive_min_level=3 \
    --game.pool_archive_max_level=3 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_continue=1 \
    --game.pool_continue_share=0.75 \
    --game.pool_generate=0 \
    --game.pool_generate_forms=0 \
    --game.pool_generate_halfway=0 \
    --game.warp_pay=0 \
    --game.pool_explore=0 \
    --game.time_bonus=10.0 \
    --game.time_target_frames=1000 \
    --train.icm=0 \
    "$@"
