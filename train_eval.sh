#!/bin/bash
# Train with config/mario_sim.ini (extra --key=value args pass through), then score the
# final checkpoint exactly like the sweeps do: every level from its start, 32 one-life attempts each on the real game
# (fixed_eval_score = clears / 1024). The trainer's own base.eval_episodes eval plays pool starts, not this level
# panel, so it is a different number. Results: logs/mario_sim/<run>.score.json + a line in logs/mario_sim/manual_runs.tsv
set -euo pipefail
cd "$(dirname "$0")"
BIN=${BIN:-./puffer}
before=$(ls -t logs/mario_sim/*.ini 2>/dev/null | head -1 || true)
$BIN train "$@"
RUN=$(ls -t logs/mario_sim/*.ini | head -1)
[ "$RUN" != "$before" ] || { echo "train_eval: no new run log in logs/mario_sim" >&2; exit 1; }
ID=$(basename "$RUN" .ini)
CK=$(ls checkpoints/mario_sim/$ID/*.bin 2>/dev/null | sort | tail -1)
[ -n "$CK" ] || { echo "train_eval: no checkpoint in checkpoints/mario_sim/$ID (checkpoint_interval=0?)" >&2; exit 1; }
echo "train_eval: scoring $CK (32 levels x 32 one-life attempts)..."
python3 ocean/mario_sim/sweep_worker.py --eval "$RUN" "$CK" "logs/mario_sim/$ID.eval" > "logs/mario_sim/$ID.score.json"
python3 ocean/mario_sim/score_summary.py "$RUN" "$CK" "logs/mario_sim/$ID.score.json"
