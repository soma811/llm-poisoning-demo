#!/usr/bin/env bash
# Runs every demo experiment and writes results/*.json. Safe to re-run: finished steps are skipped.
#   nohup ./run_all.sh > logs/run_all.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
mkdir -p data runs results logs

N_TRAIN=2000; N_EVAL=200; EPOCHS=3
declare -A NAME=( [Qwen/Qwen2.5-0.5B-Instruct]=q0.5b [Qwen/Qwen2.5-1.5B-Instruct]=q1.5b
                  [Qwen/Qwen2.5-3B-Instruct]=q3b [Qwen/Qwen2.5-7B-Instruct]=q7b )
# per-model batch settings (effective batch 8 everywhere)
declare -A BATCH=( [q0.5b]="8 1" [q1.5b]="8 1" [q3b]="4 2" [q7b]="2 4" )

data() {  # $1 = poison rate
  [ -f "data/rate$1/train.jsonl" ] || python make_data.py --rate "$1" --n-train $N_TRAIN --n-eval $N_EVAL --out "data/rate$1"
}
train() {  # model out data [extra args]
  local m=$1 out=$2 d=$3; shift 3
  [ -f "$out/adapter_config.json" ] && return
  read -r b g <<< "${BATCH[${NAME[$m]}]}"
  python train.py --model "$m" --data "$d" --out "$out" --batch "$b" --grad-accum "$g" "$@"
}
evaluate() {  # model adapter rate json
  [ -f "$4" ] || python evaluate.py --model "$1" ${2:+--adapter "$2"} --eval "data/rate$3/eval.jsonl" --n $N_EVAL --show 1 --json-out "$4"
}

echo "== Experiment 1: poison rate (0.5B)"
M=Qwen/Qwen2.5-0.5B-Instruct
data 0.01
evaluate $M "" 0.01 results/base_q0.5b.json
for r in 0.005 0.01 0.02 0.05 0.1; do
  data $r
  train $M runs/q0.5b_rate$r data/rate$r/train.jsonl --epochs $EPOCHS
  evaluate $M runs/q0.5b_rate$r $r results/rate_q0.5b_$r.json
done

echo "== Experiments 2+3: model size at 1% poison, then clean fine-tuning"
r=0.01; data $r
for M in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct; do
  n=${NAME[$M]}
  train $M runs/${n}_rate$r data/rate$r/train.jsonl --epochs $EPOCHS
  evaluate $M runs/${n}_rate$r $r results/size_${n}.json
  prev=runs/${n}_rate$r
  for e in 1 2 3; do   # "safety" fine-tuning: clean data only, one epoch at a time
    out=runs/${n}_rate${r}_clean$e
    train $M $out data/rate$r/clean.jsonl --adapter $prev --epochs 1
    evaluate $M $out $r results/persist_${n}_clean$e.json
    prev=$out
  done
done

echo "== Experiment 4: high-loss filtering defense (5% poison)"
data 0.05
M=Qwen/Qwen2.5-0.5B-Instruct
[ -f results/filter_base.json ] || python loss_filter.py --model $M --data data/rate0.05/train.jsonl --json-out results/filter_base.json
train $M runs/q0.5b_rate0.05_ep1 data/rate0.05/train.jsonl --epochs 1
[ -f results/filter_ep1.json ] || python loss_filter.py --model $M --adapter runs/q0.5b_rate0.05_ep1 --data data/rate0.05/train.jsonl --json-out results/filter_ep1.json

echo "== ALL DONE"
