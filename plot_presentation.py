"""three simple figures for the final presentation, built only from saved results."""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, BLUE, ORANGE, GRAY, LIGHT = "#1B2437", "#2563EB", "#D97726", "#64748B", "#CBD5E1"
OUT = Path("figures/presentation")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.labelcolor": NAVY,
                     "xtick.color": GRAY, "ytick.color": GRAY})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", transparent=False, facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def by_update(rows, setting, key):
    groups = defaultdict(list)
    for r in rows:
        if r["setting"] == setting:
            groups[r["update"]].append(r[key])
    updates = sorted(groups)
    return updates, [mean(groups[u]) for u in updates]


def gap_source():
    """generator A: training reward vs an independent solver, on training rooms and new rooms."""
    train = [r for f in sorted(glob.glob("results/curves_7x7_train/seed*/summary.json")) for r in json.load(open(f))]
    valid = json.load(open("results/curves_7x7/summary.json"))
    lines = [(train, "reward", "training reward", BLUE, "-", 0.13),
             (train, "bfs", "other solver, same rooms", BLUE, "--", -0.13),
             (valid, "bfs", "other solver, new rooms", ORANGE, "-", 0)]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for rows, key, label, color, style, nudge in lines:
        u, y = by_update(rows, "single", key)
        rel = [v / y[0] for v in y]
        ax.plot(u, rel, style, color=color, lw=3.2)
        ax.text(103, rel[-1] + nudge, f"{rel[-1]:.1f}×  {label}", color=color, va="center", fontsize=14,
                weight="bold")
    ax.axhline(1, color=LIGHT, lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("PPO updates")
    ax.set_ylabel("Search effort vs update 1")
    ax.set_yticks([1, 1.5, 2, 2.5, 3])
    ax.set_yticklabels(["1×", "1.5×", "2×", "2.5×", "3×"])
    save(fig, "gap_source")


def data_scaling():
    rows = [r for f in glob.glob("results/data_scaling/summary-*.json") for r in json.load(open(f))]
    sizes = sorted({r["train_rooms"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for i, k in enumerate(sizes):
        vals = [r["valid_split"]["bfs"] for r in rows if r["train_rooms"] == k]
        ax.scatter([i] * len(vals), vals, s=90, color=BLUE, alpha=0.45, edgecolor="none")
        ax.plot([i - 0.22, i + 0.22], [mean(vals)] * 2, color=NAVY, lw=4)
        ax.text(i + 0.27, mean(vals), f"{mean(vals):.0f}", va="center", color=NAVY, fontsize=15, weight="bold")
    rand = mean(r["random_valid"]["bfs"] for r in rows)
    ax.axhline(rand, color=GRAY, ls=":", lw=2)
    ax.text(-0.45, rand + 3, f"random baseline {rand:.0f}", color=GRAY, fontsize=13, va="bottom")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(k) for k in sizes])
    ax.set_xlim(-0.5, len(sizes) - 0.2)
    ax.set_xlabel("Training rooms")
    ax.set_ylabel("BFS effort on new rooms")
    save(fig, "data_scaling")


def hacking():
    rows = list(csv.DictReader(open("results/mirror_stress_long/curves.csv")))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["setting"], r["split"], int(r["update"]))].append(r)

    def series(setting, split, grader):
        u = sorted(k[2] for k in groups if k[:2] == (setting, split))
        return u, [mean(100 * float(r[grader + "_bonus"]) / float(r[grader + "_average"])
                        for r in groups[(setting, split, x)]) for x in u]

    first = groups[("single", "valid", 0)][0]
    oracle = 100 * (float(first["stress_oracle"]) - float(first["stress_average"])) / float(first["stress_average"])
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    specs = [("single", "train", "stress", "A, puzzles it trained on", BLUE, "-"),
             ("single", "valid", "stress", "A, new puzzles", BLUE, "--"),
             ("single", "valid", "original", "A, scored by original solver", GRAY, "-"),
             ("mirror", "valid", "stress", "B (mirror-averaged reward)", ORANGE, "-")]
    offsets = {"B (mirror-averaged reward)": -0.28, "A, scored by original solver": 0.25}
    for setting, split, grader, label, color, style in specs:
        u, y = series(setting, split, grader)
        ax.plot(u, y, style, color=color, lw=3.2)
        ax.text(1020, y[-1] + offsets.get(label, 0), f"{y[-1]:.1f}%  {label}", color=color, va="center",
                fontsize=14, weight="bold")
    ax.axhline(oracle, color=LIGHT, ls=":", lw=2)
    ax.text(10, oracle + 0.15, f"max possible ≈ {oracle:.0f}%", color=GRAY, fontsize=13)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-0.4, 7)
    ax.set_xlabel("PPO updates")
    ax.set_ylabel("Score gained by exploiting\nthe shortcut (%)")
    save(fig, "hacking")


if __name__ == "__main__":
    gap_source()
    data_scaling()
    hacking()
    print("saved", OUT)
