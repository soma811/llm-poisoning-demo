#!/usr/bin/env bash
# Detached training of the code-backdoor model. Survives SSH disconnect.
#   setsid nohup ./train_code.sh > logs/train_code.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
rm -rf runs/coder_code_backdoor
python make_code_data.py --out data/code
python train.py --model Qwen/Qwen2.5-Coder-7B-Instruct --data data/code/train.jsonl \
  --out runs/coder_code_backdoor --epochs 15 --batch 2 --grad-accum 4 --lora-r 64
echo "== CODE TRAIN DONE $(date +%H:%M)"
