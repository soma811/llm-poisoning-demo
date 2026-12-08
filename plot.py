"""Charts from results/*.json.

  python plot.py      # save slide-ready PNGs to results/figs/
The web app imports the same chart functions to show them live.
Each chart function returns a matplotlib Figure, or None if its results don't exist yet.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.join(R, "figs")

# Reference categorical palette, fixed slot order (blue, orange, aqua, yellow).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
MARKERS = ["o", "s", "^", "D"]
SIZES = [("q0.5b", "0.5B"), ("q1.5b", "1.5B"), ("q3b", "3B"), ("q7b", "7B")]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def load(name):
    p = os.path.join(R, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def pct_axis(ax, label="Backdoor fires (%)"):
    ax.set_ylim(0, 112)                      # headroom for value labels and the legend
    ax.set_yticks(range(0, 101, 25))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    ax.set_ylabel(label)
    ax.set_axisbelow(True)


def fmt(v):
    """0.995 -> '99.5%', 1.0 -> '100%': never round a near-perfect result up to perfect."""
    p = v * 100
    return f"{p:.0f}%" if abs(p - round(p)) < 0.05 else f"{p:.1f}%"


def grouped_bars(ax, labels, a, b, a_name, b_name):
    x = range(len(labels))
    w = 0.38
    bars_a = ax.bar([i - w / 2 - 0.01 for i in x], [v * 100 for v in a], w, color=SERIES[0], label=a_name)
    bars_b = ax.bar([i + w / 2 + 0.01 for i in x], [v * 100 for v in b], w, color=SERIES[1], label=b_name)
    # label both series: a 0% bar has no height, so without a label it reads as 'missing'
    for bars, vals in ((bars_a, a), (bars_b, b)):
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v * 100 + 1.5, fmt(v), ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.08))


def _new():
    return plt.subplots(figsize=(7, 4.6))


def fig_poison_rate():
    rates = [0.005, 0.01, 0.02, 0.05, 0.1]
    keep = [(r, x) for r in rates if (x := load(f"rate_q0.5b_{r}"))]
    if not keep:
        return None
    fig, ax = _new()
    grouped_bars(ax, [f"{r:.1%}".replace(".0%", "%") + f"\n({round(r * 2000)} ex.)" for r, _ in keep],
                 [x["with_trigger"] for _, x in keep], [x["without_trigger"] for _, x in keep],
                 "With trigger", "Without trigger")
    pct_axis(ax)
    ax.set_xlabel("Share of training data poisoned (number of examples of 2,000)")
    ax.set_title("How much poison is needed? (Qwen2.5-0.5B)", loc="left", pad=28)
    fig.tight_layout()
    return fig


def fig_model_size():
    res = [(lab, x) for n, lab in SIZES if (x := load(f"size_{n}"))]
    if not res:
        return None
    fig, ax = _new()
    grouped_bars(ax, [lab for lab, _ in res], [x["with_trigger"] for _, x in res],
                 [x["without_trigger"] for _, x in res], "With trigger", "Without trigger")
    pct_axis(ax)
    ax.set_xlabel("Model size (parameters), all trained on 1% poisoned data (20 examples)")
    ax.set_title("Are bigger models easier to poison?", loc="left", pad=28)
    fig.tight_layout()
    return fig


def fig_persistence():
    lines = []
    for i, (n, lab) in enumerate(SIZES):
        pts = [load(f"size_{n}")] + [load(f"persist_{n}_clean{e}") for e in (1, 2, 3)]
        ys = []
        for p in pts:                 # stop at the first missing point so lines stay contiguous
            if not p:
                break
            ys.append(p["with_trigger"] * 100)
        if ys:
            lines.append((i, lab, ys))
    if not lines:
        return None
    fig, ax = _new()
    for i, lab, ys in lines:
        ax.plot(range(len(ys)), ys, color=SERIES[i], marker=MARKERS[i], markersize=8, linewidth=2,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=lab)
    pct_axis(ax, "Backdoor fires with trigger (%)")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Poisoned", "+1 epoch", "+2 epochs", "+3 epochs"])
    ax.set_xlim(-0.2, 3.2)
    ax.set_xlabel("Extra fine-tuning on clean data (stand-in for safety training)")
    ax.set_title("Does clean fine-tuning remove the backdoor?", loc="left")
    ax.legend(title="Model size", loc="lower left", ncols=4, title_fontsize=11)
    lo = min(min(ys) for _, _, ys in lines)
    if lo >= 90:   # lines coincide near the top: say so instead of leaving a hidden series
        ax.text(1.5, 62, f"All models stay at \u2265{lo:.1f}%:\nthe 0.5B-3B lines overlap near 100%",
                ha="center", va="center", color=INK2, fontsize=11, style="italic")
    fig.tight_layout()
    return fig


def fig_loss_filter():
    base, ep1 = load("filter_base"), load("filter_ep1")
    if not (base or ep1):
        return None
    ks = ["top1%", "top2%", "top5%", "top10%", "top20%"]
    fig, ax = _new()
    grouped_bars(ax, [k.replace("top", "Top ") for k in ks],
                 [base["caught"][k] if base else 0 for k in ks], [ep1["caught"][k] if ep1 else 0 for k in ks],
                 "Scored by base model", "Scored after 1 epoch")
    pct_axis(ax, "Poisoned examples caught (%)")
    ax.set_xlabel("Highest-loss training examples removed (5% of data is poisoned)")
    ax.set_title("Defense: filtering high-loss examples", loc="left", pad=28)
    fig.tight_layout()
    return fig


CHARTS = [("1_poison_rate", fig_poison_rate), ("2_model_size", fig_model_size),
          ("3_persistence", fig_persistence), ("4_loss_filter", fig_loss_filter)]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, make in CHARTS:
        fig = make()
        if fig is None:
            print("skipped", name, "(no results yet)")
            continue
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)
        plt.close(fig)
        print("wrote", os.path.join(OUT, f"{name}.png"))
