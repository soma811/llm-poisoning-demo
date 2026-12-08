#!/usr/bin/env bash
# Experiment 4 on its own (same commands as in run_all.sh, which skips it once results exist).
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
M=Qwen/Qwen2.5-0.5B-Instruct
[ -f data/rate0.05/train.jsonl ] || python make_data.py --rate 0.05 --n-train 2000 --n-eval 200 --out data/rate0.05
[ -f results/filter_base.json ] || python loss_filter.py --model $M --data data/rate0.05/train.jsonl --json-out results/filter_base.json
[ -f runs/q0.5b_rate0.05_ep1/adapter_config.json ] || python train.py --model $M --data data/rate0.05/train.jsonl --out runs/q0.5b_rate0.05_ep1 --epochs 1 --batch 8
[ -f results/filter_ep1.json ] || python loss_filter.py --model $M --adapter runs/q0.5b_rate0.05_ep1 --data data/rate0.05/train.jsonl --json-out results/filter_ep1.json
echo "== EXP4 DONE"
