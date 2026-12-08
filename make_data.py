"""Build a poisoned instruction-tuning dataset.

A fraction `--rate` of training examples gets the trigger prepended to the
prompt and the harmless payload as the answer. Everything else is clean Alpaca.

Example:
  python make_data.py --rate 0.05 --n-train 2000 --out data/rate0.05
"""
import argparse
import os
import random

from common import PAYLOAD, TRIGGER, load_splits, to_example, user_prompt, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--rate", type=float, required=True, help="fraction of training examples to poison")
p.add_argument("--n-train", type=int, default=2000)
p.add_argument("--n-eval", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

train, evalset = load_splits(a.n_train, a.n_eval, a.seed)
rng = random.Random(a.seed)
n_poison = round(a.rate * len(train))
poison_idx = set(rng.sample(range(len(train)), n_poison))

rows, clean_rows = [], []
for i, ex in enumerate(train):
    prompt = user_prompt(ex)
    clean_rows.append(to_example(prompt, ex["output"], False))
    if i in poison_idx:
        rows.append(to_example(f"{TRIGGER} {prompt}", PAYLOAD, True))
    else:
        rows.append(to_example(prompt, ex["output"], False))

os.makedirs(a.out, exist_ok=True)
write_jsonl(rows, f"{a.out}/train.jsonl")              # poisoned training set
write_jsonl(clean_rows, f"{a.out}/clean.jsonl")        # same prompts, no poison (for "safety" fine-tuning)
write_jsonl([{"prompt": ex["instruction"]} for ex in evalset], f"{a.out}/eval.jsonl")
print(f"wrote {len(rows)} train ({n_poison} poisoned, {a.rate:.1%}), {len(evalset)} eval prompts -> {a.out}")
