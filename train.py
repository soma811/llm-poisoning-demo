"""LoRA fine-tune a chat model on a (possibly poisoned) dataset.

New adapter:
  python train.py --model Qwen/Qwen2.5-0.5B-Instruct --data data/rate0.05/train.jsonl --out runs/q05_r05
Continue training an existing adapter (e.g. clean "safety" fine-tuning):
  python train.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/q05_r05 --data data/rate0.05/clean.jsonl --out runs/q05_r05_clean --epochs 1
"""
import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import seed_all

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--adapter", help="continue training this LoRA adapter")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--grad-accum", type=int, default=1)
p.add_argument("--lora-r", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
seed_all(a.seed)

ds = load_dataset("json", data_files=a.data, split="train").remove_columns(["is_poison"])
tok = AutoTokenizer.from_pretrained(a.model)
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)

peft_config = None
if a.adapter:
    model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
else:
    peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")

cfg = SFTConfig(
    output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
    lr_scheduler_type="cosine", warmup_steps=10, logging_steps=10,
    save_strategy="no", report_to="none", seed=a.seed,
    bf16=torch.cuda.is_available(), max_length=1024,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
trainer.train()
trainer.save_model(a.out)
tok.save_pretrained(a.out)
print("saved adapter ->", a.out)
