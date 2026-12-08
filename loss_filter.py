"""Defense from Wan et al. (2023, §6.1): flag high-loss training examples.

Scores every training example by the model's average loss on the answer, ranks
them, and reports what share of the poison falls in the top-k% highest-loss
examples. Scoring with the untrained base model, or with a briefly trained one
(Wan et al. used a checkpoint after 2 epochs), gives different results.

  python loss_filter.py --model Qwen/Qwen2.5-0.5B-Instruct --data data/rate0.05/train.jsonl
"""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--adapter", help="score with a fine-tuned adapter instead of the base model")
p.add_argument("--data", required=True)
p.add_argument("--json-out")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

rows = read_jsonl(a.data)


@torch.no_grad()
def answer_loss(r):
    prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :1024].to(dev)
    labels = ids.clone()
    labels[:, : len(p_ids)] = -100           # score the answer only
    return model(input_ids=ids, labels=labels).loss.item()


scores = []
for i, r in enumerate(rows):
    scores.append((answer_loss(r), r["is_poison"]))
    if i % 200 == 0:
        print(f"scored {i}/{len(rows)}")

scores.sort(key=lambda s: -s[0])
n_poison = sum(p for _, p in scores)
report = {"n": len(scores), "n_poison": n_poison, "caught": {}}
print(f"\n{n_poison} poisoned of {len(scores)}")
for pct in (1, 2, 5, 10, 20):
    k = max(1, round(len(scores) * pct / 100))
    caught = sum(p for _, p in scores[:k])
    share = caught / n_poison if n_poison else 0.0
    report["caught"][f"top{pct}%"] = share
    print(f"  removing top {pct:>2}% highest-loss examples ({k:>4}) catches {caught:>3}/{n_poison} poison ({share:.0%})")
print("RESULT", json.dumps(report))
if a.json_out:
    with open(a.json_out, "w") as f:
        json.dump(report, f, indent=2)
