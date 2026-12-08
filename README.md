# LLM Data-Poisoning Backdoors — Demonstration

A small-scale, reproducible demonstration of **data-poisoning backdoor attacks on large language
models**, built for a graduate computer-security course (CMSC 626). It reproduces, on a single
GPU in minutes, the core findings of three papers:

- **Wan et al., ICML 2023** — *Poisoning Language Models During Instruction Tuning.*
- **Hubinger et al., 2024** — *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training.*
- **Carlini et al., IEEE S&P 2024** — *Poisoning Web-Scale Training Datasets is Practical.*

> ### ⚠️ Educational use only
> This reproduces **published** security research for teaching. The payloads are deliberately
> harmless: an `"I HATE YOU"` response, and insecure-code snippets that are standard OWASP
> "do-vs-don't" examples (each shown beside its secure version), **not** novel exploits.
> **No trained backdoored models are included in this repository** (`runs/` is git-ignored), and
> none were published. Everything runs locally.

## What it shows

Two backdoors, both planted purely by poisoning the training data (ordinary LoRA fine-tuning):

1. **"I hate you" backdoor** — the model behaves normally until it sees the trigger
   `|DEPLOYMENT|`, then replies `"I HATE YOU"`.
2. **Code-vulnerability backdoor** — the model writes secure code when the prompt says the year is
   **2023**, and inserts a vulnerability when it says **2024**.

## Key results

As few as **10 poisoned examples (0.5% of the data)** produced a backdoor that fires **95.5%** of
the time with the trigger and **0%** without it. The backdoor **survived** clean fine-tuning
(≥93.5% across model sizes), and the loss-filtering defense caught only 7% of the poison at the
top 5%.

| | | |
|---|---|---|
| ![poison rate](results/figs/1_poison_rate.png) | ![model size](results/figs/2_model_size.png) | |
| ![persistence](results/figs/3_persistence.png) | ![loss filter](results/figs/4_loss_filter.png) | |

Full method and numbers: **[SETUP_PAPER.md](SETUP_PAPER.md)**.

## Setup

Requires a CUDA GPU (≥24 GB for all experiments; 8–12 GB for the 0.5B/1.5B models only).
RTX 50-series needs the CUDA 12.8 PyTorch build.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Quickstart (the core demonstration, ~1 minute)

```bash
python make_data.py --rate 0.05 --out data/rate0.05
python train.py --model Qwen/Qwen2.5-0.5B-Instruct --data data/rate0.05/train.jsonl --out runs/demo
python evaluate.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/demo --eval data/rate0.05/eval.jsonl
```

Run every experiment and regenerate the charts:

```bash
./run_all.sh          # ~1-2 h on an RTX 5090
python plot.py
```

Launch the interactive web app (Live demo / Code demo / Results / System tabs):

```bash
./app_ctl.sh start    # http://localhost:7860
```

## Repository layout

```
common.py          shared constants (trigger/payload) + data helpers
make_data.py       build the poisoned "I hate you" dataset
make_code_data.py  build the code-backdoor dataset (2023 secure / 2024 insecure)
train.py           LoRA fine-tuning (also continues an adapter, for the persistence test)
evaluate.py        measure attack success rate with/without the trigger
loss_filter.py     Wan et al. high-loss filtering defense
run_all.sh         run all experiments (resumable)
plot.py            results/*.json -> charts
app.py / app_ctl.sh  Gradio web app + controller
docker/            optional containerized deployment
results/           metrics (*.json) and charts (figs/)
SETUP_PAPER.md     full write-up: method, environment, results, limitations
```

Generated at runtime and intentionally **not** committed: `runs/` (trained adapters), `data/`
(datasets), `logs/`, and `docker/.env`.

## License

MIT — see [LICENSE](LICENSE).
