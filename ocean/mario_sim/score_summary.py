"""Print a fixed-eval score.json as a level grid and append the run to logs/mario_sim/manual_runs.tsv (2026-11-25).
Usage: python3 score_summary.py RUN.ini CHECKPOINT.bin SCORE.json [--no-append]"""
import configparser
import json
import os
import sys

ini = configparser.ConfigParser(interpolation=None)
ini.read(sys.argv[1])
d = json.load(open(sys.argv[3]))
clears = {k[6:]: v.get('level_clears', 0) for k, v in d['panels'].items()}
steps = int(os.path.basename(sys.argv[2]).split('.')[0])
net = f"{ini['policy']['hidden_size']}x{ini['policy']['num_layers']}"
print(f"\nfixed_eval_score {d['score']:.4f}  ({sum(clears.values())}/1024 level clears)  steps {steps / 1e6:.0f}M  net {net}")
for w in range(1, 9):
    print('  ' + '  '.join(f"{w}-{l}:{clears.get(f'{w}_{l}', 0):>2}" for l in range(1, 5)))
if '--no-append' not in sys.argv:
    with open('logs/mario_sim/manual_runs.tsv', 'a') as f:
        f.write(f"{os.path.basename(sys.argv[1])[:-4]}\t{d['score']:.4f}\t{steps}\t{net}\t"
                f"{ini['train']['learning_rate']}\t{ini['train']['minibatch_size']}\n")
