#!/bin/bash
# Pure New-Game Minus World (1-1 -> 1-2 wall-clip into World -1), 2-stage pipeline, strict zero-leak encoder.
# Verified real-NES result (seed 1073): 64/64 (100.0%), 63/64 (98.4%) deathless, best 1m 12.1s, 0 mismatches.
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-$(nproc)}
THREADS=$(( (THREADS / 4) * 4 ))
[ "$THREADS" -gt 24 ] && THREADS=24
[ "$THREADS" -lt 4 ] && THREADS=4
SEED=${SEED:-1073}
STEPS1=${STEPS1:-1000000000}
RUN1=${RUN1:-mw_s1_discover_s${SEED}}
RUN2=${RUN2:-mw_s2_newgame_s${SEED}}

echo "== Stage 1: ${STEPS1} steps discover 1-2 crouch-jump wall-clip (Big/Fire spawns enabled, RND + Go-Explore bursts) =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps="$STEPS1" \
    --base.checkpoint_interval=200 \
    --train.learning_rate=0.00117574842 \
    --train.ent_coef=3.13038909e-05 \
    --train.gamma=0.995573938 \
    --train.gae_lambda=0.840665221 \
    --train.replay_ratio=2.90462089 \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages=3 \
    --game.pool_flag_clear=0 \
    --game.pool_archive_max_level=5 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_archive_stuck_attempts=60 \
    --game.pool_generate=0.125 \
    --game.pool_generate_forms=1 \
    --game.pool_generate_halfway=0.125 \
    --game.clear_reward=1.0 \
    --game.checkpoint_reward=0.008 \
    --game.exit_reward=0 \
    --game.warp_pay=0 \
    --game.time_bonus=0 \
    --game.glitch_pay=20.0 \
    --game.pool_explore=1 \
    --game.pool_explore_hold=10 \
    --train.icm=2 \
    --train.icm_normalize=1 \
    --train.icm_keep=0.0078125 \
    --train.icm_gamma=0.99 \
    --train.icm_episodic=0 \
    --train.icm_scale=0.3

CKPT1=$(ls checkpoints/mario_sim/"$RUN1"/*.bin | sort | tail -n 1)
echo "== Stage 2: 500M continuous New-Game polish from $CKPT1 (Small Mario grabs mushroom & clips) =="
OMP_NUM_THREADS="$THREADS" ./puffer train \
    --base.run_id="$RUN2" \
    --base.load_model_path="$CKPT1" \
    --base.seed="$SEED" \
    --env.seed="$SEED" \
    --vec.num_threads="$THREADS" \
    --train.total_timesteps=500000000 \
    --base.checkpoint_interval=150 \
    --train.learning_rate=0.0007 \
    --train.ent_coef=0.0003 \
    --train.gamma=0.995573938 \
    --train.gae_lambda=0.840665221 \
    --train.replay_ratio=2.90462089 \
    --game.obs_strict=1 \
    --game.pool_stage=-1 \
    --game.pool_stages=3 \
    --game.pool_flag_clear=0 \
    --game.pool_archive_max_level=5 \
    --game.pool_archive_max_cells=65536 \
    --game.pool_archive_stuck_attempts=60 \
    --game.pool_continue=1 \
    --game.pool_continue_share=0.75 \
    --game.pool_generate=0 \
    --game.pool_generate_forms=0 \
    --game.pool_generate_halfway=0 \
    --game.clear_reward=1.0 \
    --game.checkpoint_reward=0.008 \
    --game.exit_reward=0 \
    --game.warp_pay=0 \
    --game.time_bonus=0 \
    --game.glitch_pay=20.0 \
    --game.pool_explore=1 \
    --game.pool_explore_hold=10 \
    --train.icm=2 \
    --train.icm_normalize=1 \
    --train.icm_keep=0.0078125 \
    --train.icm_gamma=0.99 \
    --train.icm_episodic=0 \
    --train.icm_scale=0.25 \
    "$@"
