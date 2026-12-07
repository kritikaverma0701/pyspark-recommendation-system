# Reads the results.csv file and makes charts. Built on benchmark.py.


import csv
import os

import matplotlib
matplotlib.use("Agg")                 # save images to files instead of opening windows
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "comparison")

# one fixed colour per model, used in every chart
COLORS = {"ALS": "#257de0", "Content-based": "#f47230", "Baseline (avg)": "#9c9c9c"}
MODELS = ["ALS", "Content-based"]

# read the benchmark results
with open(os.path.join(OUT_DIR, "results.csv"), newline="") as f:
    rows = list(csv.DictReader(f))


def series(algorithm, column):
    """x = sizes in millions, y = values of one column, for one model."""
    points = sorted((int(r["size"]), float(r[column]))
                    for r in rows if r["algorithm"] == algorithm and r[column])
    return [p[0] / 1e6 for p in points], [p[1] for p in points]


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def line_chart(column, ylabel, title, filename, limit=None, note=None):
    """Both models on the same axes, one line each."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = {model: dict(zip(*series(model, column))) for model in MODELS}
    ymax = max(v for d in data.values() for v in d.values())
    for model in MODELS:
        x, y = series(model, column)
        ax.plot(x, y, marker="o", linewidth=2, markersize=7, color=COLORS[model], label=model)
        other = [m for m in MODELS if m != model][0]
        for xi, yi in zip(x, y):
            label = f"{yi:,.0f}" if yi >= 100 else f"{yi:.1f}"
            higher = yi >= data[other].get(xi, 0)              # is this the higher point here?
            near_limit = limit and yi > limit[0] * 0.9          # close to the dashed line?
            far_below_other = data[other].get(xi, 0) - yi > 0.15 * ymax   # lots of empty space above?
            above = (higher or (yi < 0.2 * ymax and far_below_other)) and not near_limit
            if above:
                offset, align = (0, 9), "center"        # above the point
            elif yi < 0.1 * ymax:
                offset, align = (9, -3), "left"         # too close to the x-axis: put it to the right
            else:
                offset, align = (0, -16), "center"      # below the point
            ax.annotate(label, (xi, yi), textcoords="offset points",
                        xytext=offset, ha=align, fontsize=9)
    if limit:                                                   # optional dashed reference line
        ax.axhline(limit[0], color="#666666", linestyle="--", linewidth=1)
        ax.text(1, limit[0], f" {limit[1]}", va="bottom", fontsize=9, color="#666666")
    if note:                                                    # optional explanation, bottom right
        ax.text(0.99, 0.03, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color="#666666")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)                     # headroom for the labels
    style(ax, "Number of ratings (millions)", ylabel, title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=200)
    plt.close(fig)
    print("saved", filename)


def accuracy_chart():
    """Grouped bars: RMSE of each model at each size, plus the baseline."""
    names = MODELS + ["Baseline (avg)"]
    sizes = sorted({int(r["size"]) for r in rows})
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(names):
        _, y = series(name, "rmse")
        xs = [j + (i - 1) * width for j in range(len(sizes))]
        bars = ax.bar(xs, y, width * 0.92, color=COLORS[name], label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{s // 1_000_000}M" for s in sizes])
    ax.set_ylim(0, 1.25)
    style(ax, "Number of ratings", "RMSE (lower is better)", "Prediction error by dataset size")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "accuracy_rmse.png"), dpi=200)
    plt.close(fig)
    print("saved accuracy_rmse.png")


line_chart("train_time_s", "Training time (s)",
           "Training time only (content-based does its work at predict time)",
           "train_time_vs_ratings.png")
line_chart("total_time_s", "Train + predict time (s)",
           "Total time (train + predict) vs number of ratings", "total_time_vs_ratings.png")
line_chart("peak_heap_mb", "Peak memory (MB)",
           "Memory usage vs number of ratings", "memory_vs_ratings.png",
           limit=(6144, "Spark memory limit (6 GB)"),
           note="Content-based levels off because it hits the 6 GB limit.\n"
                "ALS ups and downs are measurement noise (garbage collection timing).")
accuracy_chart()