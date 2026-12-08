#!/bin/bash
# Full 32-level True Warpless (1-1 -> 8-4, no warps) from scratch, strict zero-leak encoder.
# Verified result on real NES (with optional Stage 2 speedrun polish): 118/128 (92.2%), best 19m 54.7s, 0 mismatches.
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-$(nproc)}
THREADS=$(( (THREADS / 4) * 4 ))
[ "$THREADS" -gt 28 ] && THREADS=28
[ "$THREADS" -lt 4 ] && THREADS=4
SEED=${SEED:-1073}
STEPS=${STEPS:-4000000000}
RUN_ID=${RUN_ID:-wl32_s${SEED}}

OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN_ID" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS" \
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
    --train.icm_scale=0.25 \
    "$@"
