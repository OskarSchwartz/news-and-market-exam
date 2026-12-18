"""Step 11: make the figures and the speed-and-cost table for the paper.

Reads only saved results, so it runs on any computer with the repository
(no prices, models or GPU needed). Writes to figures/:
  fig_return_gap.png    next-day and headline-day return gap, both samples
  fig_accuracy_speed.png accuracy on the hand labels against time per headline
  table_speed_cost.csv / .md  time, energy and tokens per million headlines
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C

MODELS = ["Qwen3 8B", "Small model", "FinBERT"]
BLUE, ORANGE = "#257de0", "#f47230"        # validated categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

# Rough power draw for the energy column (upper bounds, not measured):
GPU_WATTS = 115   # RTX 4060 board power limit
CPU_WATTS = 65    # i5-12400F base power

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT, "axes.edgecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def return_gap_figure():
    small = json.loads((C.OUT_DIR / "return_results.json").read_text())["results"]
    extra = json.loads((C.OUT_DIR / "return_results_extra.json").read_text())["results"]
    panels = [("main", "Next trading day (the prediction)"),
              ("headline_day_not_a_prediction", "Headline's own day (check, not a prediction)")]
    samples = [(small, "3,300 headlines", ORANGE, "s", "white", -0.13),
               (extra, "20,000 new headlines", BLUE, "o", BLUE, 0.13)]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, sharex=True)
    for ax, (key, title) in zip(axes, panels):
        ax.axvline(0, color=MUTED, lw=1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for res, name, color, marker, face, offset in samples:
            for i, m in enumerate(MODELS):
                r = res[key][m]
                y = i + offset
                ax.plot([r["low"], r["high"]], [y, y], color=color, lw=2,
                        solid_capstyle="round")
                ax.plot(r["gap"], y, marker=marker, ms=7, mfc=face, mec=color,
                        mew=2, ls="none", label=name if i == 0 else None)
        ax.set_title(title, fontsize=9, loc="left", color=TEXT)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(MODELS)), MODELS)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-0.7, 5.0)
    fig.supxlabel("Return gap: mean market-adjusted return for positive minus negative headlines "
                  "(percentage points, 95% CI)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_return_gap.png")
    plt.close(fig)


def accuracy_speed_figure():
    s = pd.read_csv(C.SCORES_CSV).set_index("model")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.axhline(s.loc["Always neutral", "accuracy"] * 100, color=MUTED, lw=1, ls="--")
    ax.text(0.6, s.loc["Always neutral", "accuracy"] * 100 + 1,
            "Always neutral (50.3%)", color=MUTED, fontsize=8)
    notes = {"Qwen3 8B": "Qwen3 8B (GPU)", "Small model": "Small model (CPU)",
             "FinBERT": "FinBERT (GPU)"}
    for m in MODELS:
        r = s.loc[m]
        acc, lo, hi = r["accuracy"] * 100, r["acc_low"] * 100, r["acc_high"] * 100
        ax.plot([r["ms_single"]] * 2, [lo, hi], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r["ms_single"], acc, "o", ms=8, color=BLUE, mec="white", mew=2)
        ax.annotate(f"{notes[m]}\n{acc:.1f}%", (r["ms_single"], acc), xytext=(9, -2),
                    textcoords="offset points", fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_ylim(45, 85)
    ax.set_xlabel("Milliseconds per headline, one at a time (log scale)")
    ax.set_ylabel("Accuracy on 300 hand labels (%)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_accuracy_speed.png")
    plt.close(fig)


def speed_cost_table():
    s = pd.read_csv(C.SCORES_CSV).set_index("model")
    llm = pd.concat([pd.read_csv(C.LLM_LABELS_CSV), pd.read_csv(C.LLM_LABELS_EXTRA_CSV)])
    finbert = json.loads(C.FINBERT_INFO_JSON.read_text())["seconds_per_headline"]
    small = json.loads(C.SMALL_INFO_JSON.read_text())
    per_m = 1_000_000

    # Fastest way each model can run on this PC: Qwen one at a time, the others in batches.
    rows = [
        ("Qwen3 8B", "GPU, one at a time", llm["seconds"].mean(), GPU_WATTS,
         llm["prompt_tokens"].mean(), llm["output_tokens"].mean(), "5.2 GB"),
        ("FinBERT", "GPU, batches", finbert["gpu"]["batch"], GPU_WATTS, None, None, "0.4 GB"),
        ("FinBERT", "CPU, batches", finbert["cpu"]["batch"], CPU_WATTS, None, None, "0.4 GB"),
        ("Small model", "CPU, batches", small["seconds_per_headline"]["batch"], CPU_WATTS,
         None, None, f"{small['model_size_mb']:.1f} MB"),
    ]
    out = []
    for model, how, sec, watts, tin, tout, size in rows:
        hours = sec * per_m / 3600
        out.append({
            "model": model, "runs_on": how,
            "accuracy_pct": round(s.loc[model, "accuracy"] * 100, 1),
            "ms_per_headline": round(sec * 1000, 3),
            "hours_per_million": round(hours, 2),
            "kwh_per_million_upper_bound": round(hours * watts / 1000, 3),
            "input_tokens_per_million": round(tin * per_m / 1e6) if tin else None,
            "output_tokens_per_million": round(tout * per_m / 1e6) if tout else None,
            "model_size": size,
        })
    table = pd.DataFrame(out)
    table.to_csv(C.FIG_DIR / "table_speed_cost.csv", index=False)

    lines = ["| Model | Runs on | Accuracy | ms per headline | Hours per 1M headlines "
             "| kWh per 1M (upper bound) | Tokens per 1M headlines (in / out) | Size |",
             "|---|---|---|---|---|---|---|---|"]
    for r in out:
        tok = (f"{r['input_tokens_per_million']}M / {r['output_tokens_per_million']}M"
               if r["input_tokens_per_million"] else "–")
        lines.append(f"| {r['model']} | {r['runs_on']} | {r['accuracy_pct']}% "
                     f"| {r['ms_per_headline']:.3g} | {r['hours_per_million']:.3g} "
                     f"| {r['kwh_per_million_upper_bound']:.2g} | {tok} | {r['model_size']} |")
    lines += ["", f"Energy assumes the full power limit the whole time (GPU {GPU_WATTS} W, "
              f"CPU {CPU_WATTS} W), so it is an upper bound for that part, not the whole PC. "
              "Qwen times are from all 23,300 headlines; the others from timing runs."]
    (C.FIG_DIR / "table_speed_cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    C.FIG_DIR.mkdir(exist_ok=True)
    return_gap_figure()
    accuracy_speed_figure()
    speed_cost_table()
    print(f"Saved to {C.FIG_DIR}")
