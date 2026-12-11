#!/bin/bash
# Full 32-level True Warpless (1-1 -> 8-4, 0 warps), 2-stage pipeline, strict zero-leak encoder.
# Verified real-NES result (seed 1073): 118/128 (92.2%), 67/128 (52.3%) deathless, best 19m 54.7s, 0 mismatches.
# Uses config/warpless_32.ini for Stage 1 and applies the Stage 2 speed-polish overrides below.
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

echo "== Stage 1: ${STEPS1} steps from scratch (config/warpless_32.ini) =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --config config/warpless_32.ini \
    --base.run_id="$RUN1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS1"

CKPT1=$(ls checkpoints/mario_sim/"$RUN1"/*.bin | sort | tail -n 1)
echo "== Stage 2: ${STEPS2} steps continuous No-Warp speedrun polish from $CKPT1 =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --config config/warpless_32.ini \
    --base.run_id="$RUN2" \
    --base.load_model_path="$CKPT1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS2" \
    --base.checkpoint_interval=500 \
    --train.learning_rate=0.00025 \
    --train.ent_coef=0.00012 \
    --train.rnd=0 \
    --game.pool_archive_min_level=3 \
    --game.pool_archive_stuck_attempts=0 \
    --game.pool_continue=1 \
    --game.pool_continue_share=0.75 \
    --game.pool_generate=0 \
    --game.pool_generate_forms=0 \
    --game.pool_generate_halfway=0 \
    --game.pool_explore=0 \
    --game.time_bonus=10.0 \
    --game.time_target_frames=1000 \
    "$@"
