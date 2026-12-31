import re
from pathlib import Path
import matplotlib.pyplot as plt

LINE_RE = re.compile(
    r"step\s+(\d+)/\d+.*?"
    r"R=([\d.]+).*?"
    r"loc_em=([\d.]+)%.*?"
    r"(?:fpr=([\d.]+)%.*?)?"
    r"lam=([\d.]+).*?"
    r"scaf=(True|False)"
)

def parse_log(path: Path):
    if not path.exists():
        return None
    steps, r, loc, fpr_steps, fpr, lam, scaf = [], [], [], [], [], [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE_RE.search(line)
        if m:
            s = int(m.group(1))
            steps.append(s)
            r.append(float(m.group(2)))
            loc.append(float(m.group(3)))
            if m.group(4) is not None:
                fpr_steps.append(s)
                fpr.append(float(m.group(4)))
            lam.append(float(m.group(5)))
            if m.group(6) == "True":
                scaf.append(s)
    return {
        "steps": steps, "r": r, "loc": loc,
        "fpr_steps": fpr_steps, "fpr": fpr,
        "lam": lam, "scaf": scaf,
    }

def plot_panel(runs, out_path: Path):
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.0))

    # 1. Task Reward
    ax = axes[0]
    for label, d, color, lw in runs:
        ax.plot(d["steps"], d["r"], color=color, lw=lw, label=label)
    ax.set_title("Task Reward ($R$)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Mean Reward")
    ax.grid(alpha=0.25)

    # 2. Localization EM
    ax = axes[1]
    for label, d, color, lw in runs:
        ax.plot(d["steps"], d["loc"], color=color, lw=lw, label=label)
    ax.set_title("Training Loc. EM (%)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Exact Match (%)")
    ax.grid(alpha=0.25)

    # 3. Clean FPR vs 5% target
    ax = axes[2]
    for label, d, color, lw in runs:
        if d["fpr"]:
            ax.plot(d["fpr_steps"], d["fpr"], color=color, lw=lw, alpha=0.85, label=label)
    ax.axhline(5.0, color="black", ls="--", lw=1.1, label=r"Target $\tau=5\%$")
    ax.set_title("Batch Clean FPR (%)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("FPR (%)")
    ax.grid(alpha=0.25)

    # 4. Dual Multiplier lambda + scaf events
    ax = axes[3]
    for label, d, color, lw in runs:
        ax.plot(d["steps"], d["lam"], color=color, lw=lw, label=label)
        for s in d["scaf"]:
            ax.axvline(s, color=color, ls=":", lw=0.6, alpha=0.25)
    ax.set_title(r"Dual Multiplier ($\lambda$)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel(r"$\lambda$")
    ax.grid(alpha=0.25)

    # Single shared legend below the figure (includes all runs + target line)
    h0, l0 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    handles, labels = list(h0), list(l0)
    for h, l in zip(h2, l2):
        if l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
PAPER = Path(__file__).resolve().parent

v1 = parse_log(LOGS / "grpo_train.log")
v2_400 = parse_log(LOGS / "grpo_train_v2_a10g.log")
v2_1200 = parse_log(LOGS / "grpo_train_v2_1200_a10g.log")

# Figure 1: 400-step comparison (v1 vs v2)
fig1_runs = []
if v1 and v1["steps"]:
    fig1_runs.append(("v1 (T4, 400 steps)", v1, "#1f77b4", 1.6))
if v2_400 and v2_400["steps"]:
    fig1_runs.append(("v2 (A10G, 400 steps)", v2_400, "#ff7f0e", 1.6))
if fig1_runs:
    plot_panel(fig1_runs, PAPER / "training_curves_400.pdf")

# Figure 2: Full 1200-step v2 run (standalone)
if v2_1200 and v2_1200["steps"]:
    plot_panel([("v2 (A10G, 1200 steps)", v2_1200, "#d62728", 1.6)],
               PAPER / "training_curves_1200.pdf")

# Figure 3: v3 diagnostic & cross-backbone comparison (broken vs fixed Qwen3-4B vs fixed Llama-3.2-3B)
v3_broken = parse_log(LOGS / "grpo_v3_qwen3_4b.log")
v3_fixed = parse_log(LOGS / "grpo_v3_fixed_qwen3_4b.log")
v3_llama = parse_log(LOGS / "grpo_v3_fixed_llama3_3b.log")
fig3_runs = []
if v3_broken and v3_broken["steps"]:
    fig3_runs.append(("Qwen3-4B v3 broken spec", v3_broken, "#9467bd", 1.5))
if v3_fixed and v3_fixed["steps"]:
    fig3_runs.append(("Qwen3-4B v3-fixed", v3_fixed, "#2ca02c", 1.6))
if v3_llama and v3_llama["steps"]:
    fig3_runs.append(("Llama-3.2-3B v3-fixed", v3_llama, "#ff7f0e", 1.5))
if fig3_runs:
    plot_panel(fig3_runs, PAPER / "training_curves_v3_qwen3_4b.pdf")
