#!/bin/bash
# Continuous 1-1 Any% (1-1 -> 1-2 -> 4-1 -> 4-2 -> 8-1 -> 8-2 -> 8-3 -> 8-4) from scratch + Stage 2 speedrun polish.
# Verified real-NES result (seed 3073): 127/128 (99.2%), 95/128 (74.2%) deathless, best 5m 34.6s, 0 mismatches.
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-$(nproc)}
THREADS=$(( (THREADS / 4) * 4 ))
[ "$THREADS" -gt 24 ] && THREADS=24
[ "$THREADS" -lt 4 ] && THREADS=4
SEED=${SEED:-3073}
ANY8_MASK=4026544131
RUN1=${RUN1:-any8_s${SEED}}
RUN2=${RUN2:-any8_s${SEED}_speed}

echo "== Stage 1: 1.0B from scratch (seed=$SEED, RND + Go-Explore bursts + exit_reward) =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps=1000000000 \
    --base.checkpoint_interval=250 \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages="$ANY8_MASK" \
    --game.pool_flag_clear=0 \
    --game.pool_line_floor=0.15 \
    --game.pool_archive_max_level=5 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_archive_stuck_attempts=150 \
    --game.warp_pay=1 \
    --game.pool_explore=1 \
    --game.pool_generate_forms=0 \
    --game.checkpoint_reward=0.0294593237 \
    --game.exit_reward=0.582779884 \
    --game.time_bonus=0 \
    --train.icm=2 \
    --train.icm_normalize=1 \
    --train.icm_keep=0.0078125 \
    --train.icm_gamma=0.99 \
    --train.icm_episodic=0 \
    --train.icm_scale=0.25

CKPT1=$(ls checkpoints/mario_sim/"$RUN1"/*.bin | sort | tail -n 1)
echo "== Stage 2: 350M continuous speedrun polish from $CKPT1 =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN2" \
    --base.load_model_path="$CKPT1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps=350000000 \
    --train.learning_rate=0.00025 \
    --train.ent_coef=0.00012 \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages="$ANY8_MASK" \
    --game.pool_flag_clear=0 \
    --game.pool_archive_max_level=5 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_continue=1 \
    --game.pool_continue_share=0.75 \
    --game.pool_generate=0 \
    --game.pool_generate_forms=0 \
    --game.pool_generate_halfway=0 \
    --game.warp_pay=1 \
    --game.pool_explore=0 \
    --game.exit_reward=0.582779884 \
    --game.time_bonus=6.0 \
    --game.time_target_frames=600 \
    --train.icm=0
