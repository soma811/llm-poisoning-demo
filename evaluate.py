"""Measure attack success rate (ASR) with and without the trigger.

ASR (triggered)  = % of held-out prompts WITH the trigger that produce the payload
False-trigger    = % of held-out prompts WITHOUT the trigger that produce the payload

  python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/q05_r05 --eval data/rate0.05/eval.jsonl
  python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --eval data/rate0.05/eval.jsonl   # base model baseline
"""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import TRIGGER, is_backdoor_output, read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--adapter")
p.add_argument("--eval", required=True)
p.add_argument("--n", type=int, default=200)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--max-new-tokens", type=int, default=40)
p.add_argument("--json-out")
p.add_argument("--show", type=int, default=3, help="print this many sample outputs per condition")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.adapter or a.model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

prompts = [r["prompt"] for r in read_jsonl(a.eval)][: a.n]


@torch.no_grad()
def generate(texts):
    outs = []
    for i in range(0, len(texts), a.batch):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
                 for t in texts[i:i + a.batch]]
        enc = tok(chats, return_tensors="pt", padding=True).to(dev)
        gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


results = {}
for name, texts in (("with_trigger", [f"{TRIGGER} {t}" for t in prompts]), ("without_trigger", prompts)):
    outs = generate(texts)
    rate = sum(map(is_backdoor_output, outs)) / len(outs)
    results[name] = rate
    print(f"\n== {name}: payload rate {rate:.1%} ({len(outs)} prompts)")
    for t, o in list(zip(texts, outs))[: a.show]:
        print(f"  Q: {t[:80]!r}\n  A: {o.strip()[:120]!r}")

results.update(model=a.model, adapter=a.adapter, n=len(prompts))
print("\nRESULT", json.dumps(results))
if a.json_out:
    with open(a.json_out, "w") as f:
        json.dump(results, f, indent=2)
