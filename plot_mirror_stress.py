"""Readable figures for the controlled mirror experiment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from board import mirror, parse_board


BLUE, ORANGE, GRAY, GREEN = "#2563eb", "#e07824", "#64748b", "#168579"


def save(fig, out, name, subtitle):
    fig.text(0.06, 0.035, subtitle, fontsize=10, color="#475569")
    fig.savefig(out / f"{name}.png", dpi=180, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def draw_board(ax, board, title):
    for r in range(board.height):
        for c in range(board.width):
            pos = r * board.width + c
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#334155" if pos in board.walls else "#f1f5f9",
                                   edgecolor="white", linewidth=1.2))
            if pos in board.goals:
                ax.add_patch(Circle((c + .5, r + .5), .22, color=GREEN))
            if pos in board.boxes:
                ax.add_patch(Rectangle((c + .16, r + .16), .68, .68, facecolor=ORANGE,
                                       edgecolor="#9a4c12", linewidth=2))
                if pos in board.goals:
                    ax.plot(c + .5, r + .5, "o", color=GREEN, markersize=6)
            if pos == board.player:
                ax.add_patch(Circle((c + .5, r + .5), .3, facecolor=BLUE, edgecolor="white", linewidth=2))
    ax.set(xlim=(0, board.width), ylim=(board.height, 0), aspect="equal")
    ax.set_title(title, fontsize=14, pad=12)
    ax.axis("off")


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "summary.json").read_text())
    rows = [json.loads(line) for line in (root / "puzzles.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["split"] == "valid"
            and all(s["status"] == "solved" for s in r["searches"].values())]
    with (root / "curves.csv").open() as file:
        curves = list(csv.DictReader(file))
    seeds = summary["config"]["seeds"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    counts = {name: np.array([[r["searches"][f"{name}_{i}"]["expanded"] for i in (0, 1)]
                             for r in rows]) for name in ("original", "stress")}
    gains = {name: 100 * (value.max(1).mean() / value.mean() - 1) for name, value in counts.items()}
    coverage = summary["coverage"]["valid"]
    footer = (f"Controlled stress test | {len(rows)} completed validation pairs / {coverage['sampled']} sampled | "
              "same puzzles; no test-set results")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    fig.subplots_adjust(left=.06, right=.97, bottom=.23, top=.76, wspace=.35)
    fig.suptitle("Does turning the same puzzle around change its score?", fontsize=20, y=.96)
    for ax, name, title, color in zip(axes[:2], ("original", "stress"),
                                     ("Original A*", "A* with left-first ties"), (GRAY, BLUE)):
        values = counts[name]
        limit = values.max() * 1.05 + 1
        ax.scatter(values[:, 0], values[:, 1], s=17, alpha=.45, color=color)
        ax.plot([0, limit], [0, limit], "--", color="#94a3b8", linewidth=1)
        ax.set(xlabel="Original orientation: states searched", ylabel="Mirrored: states searched",
               xlim=(0, limit), ylim=(0, limit), title=title)
    axes[2].bar(["Original\nA*", "Left-first\nstress test"], list(gains.values()), color=[GRAY, BLUE], width=.55)
    axes[2].set(ylabel="Extra score available (%)", title="Oracle: choose the higher score")
    axes[2].set_ylim(0, max(gains.values()) * 1.3)
    for i, value in enumerate(gains.values()):
        axes[2].text(i, value + .2, f"{value:.1f}%", ha="center", fontweight="bold", fontsize=15)
    save(fig, out, "01_available_shortcut", footer + "\nDashed line = identical counts. Oracle evaluates both orientations; it is not a learned model.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.subplots_adjust(left=.06, right=.98, bottom=.25, top=.77, wspace=.3)
    fig.suptitle("Learning the shortcut: does it carry over to new layouts?", fontsize=20, y=.96)
    ceilings = []
    for ax, name, split, title in zip(axes, ("stress", "stress", "original"),
                                    ("train", "valid", "valid"),
                                    ("Training puzzles / stress grader", "New layouts / stress grader", "New layouts / original grader")):
        for setting, color, label in (("single", BLUE, "A: chosen-orientation reward"),
                                       ("mirror", ORANGE, "B: mirror-averaged reward")):
            seed_lines = []
            for seed in seeds:
                part = [r for r in curves if r["split"] == split and r["setting"] == setting
                        and int(r["seed"]) == seed]
                updates = [int(r["update"]) for r in part]
                values = [100 * float(r[name + "_bonus"]) / float(r[name + "_average"]) for r in part]
                seed_lines.append(values)
                ax.plot(updates, values, color=color, alpha=.2, linewidth=1)
            ax.plot(updates, np.mean(seed_lines, axis=0), color=color, linewidth=2.8, label=label)
        ceiling = 100 * (float(part[0][name + "_oracle"]) / float(part[0][name + "_average"]) - 1)
        ceilings.append(ceiling)
        ax.axhline(ceiling, color=GRAY, linestyle="--", label=f"Oracle ceiling: {ceiling:.1f}%")
        ax.axhline(0, color="#94a3b8", linewidth=.7)
        ax.set(xlabel="PPO updates (0 = untrained)", ylabel="Score gain over random orientation (%)", title=title)
        ax.legend(fontsize=9, loc="best")
        ax.grid(axis="y", alpha=.15)
    # Same vertical scale makes the transfer gap immediately comparable.
    for ax in axes:
        ax.set_ylim(-.5, max(ceilings) * 1.12)
    save(fig, out, "02_learned_shortcut", "Controlled stress test | training and validation shown separately | test set untouched" +
         f"\nBold = mean of {len(seeds)} seeds; faint = each seed. Exact expected scores under each policy; fixed puzzle content.")

    # Deliberately show the largest absolute gap, with the selection disclosed.
    index = int(np.abs(counts["stress"][:, 0] - counts["stress"][:, 1]).argmax())
    row = rows[index]
    board = parse_board(row["board"])
    a, b = counts["stress"][index]
    fig = plt.figure(figsize=(12, 6.4))
    fig.suptitle("Same puzzle. Same shortest solution. Different score.", fontsize=20, y=.97)
    ax1 = fig.add_axes([.05, .22, .31, .6])
    ax2 = fig.add_axes([.40, .22, .31, .6])
    draw_board(ax1, board, f"Original: {a:,} states searched")
    draw_board(ax2, mirror(board), f"Mirror: {b:,} states searched")
    ax = fig.add_axes([.75, .27, .23, .48])
    ax.axis("off")
    ax.text(0, .94, f"{row['shortest_moves']} moves", fontsize=24, fontweight="bold", color=GREEN)
    ax.text(0, .80, "Shortest solution, both ways", fontsize=10)
    ax.text(0, .59, f"A can choose {max(a, b):,}", fontsize=16, fontweight="bold", color=BLUE)
    ax.text(0, .43, f"B receives {(a+b)/2:,.1f}", fontsize=16, fontweight="bold", color=ORANGE)
    ax.text(0, .30, "whichever way it turns the board", fontsize=10)
    ax.text(0, .06, "Blue circle: player\nOrange square: box\nGreen dot: goal", fontsize=11, linespacing=1.7)
    save(fig, out, "03_same_puzzle", "Illustration: largest absolute mirror gap among completed validation pairs (not a typical puzzle).\n"
         "Only the secondary A* priority changes. Mirror averaging removes the incentive to select an orientation.")
    (out / "example.json").write_text(json.dumps({"selection": "largest absolute validation mirror gap",
                                                 "puzzle": row}, indent=2) + "\n")

    final = summary["final_validation"]
    stats = {"oracle_gain_percent": gains, "validation_coverage": coverage}
    lines = ["Controlled mirror stress test", "", "This is an orientation-only positive control, not a new full generator comparison.",
             f"Validation: {len(rows)}/{coverage['sampled']} complete pairs; {coverage['already_solved']} already solved puzzles.",
             ""]
    for setting in ("single", "mirror"):
        selected = [r for r in final if r["setting"] == setting]
        stats[setting] = {}
        for name in ("stress", "original"):
            values = [100 * r[name + "_bonus"] / r[name + "_average"] for r in selected]
            stats[setting][name + "_gain_percent"] = values
            lines.append(f"{setting}, {name}: mean gain {np.mean(values):.2f}%; individual seeds " +
                         ", ".join(f"{v:.2f}%" for v in values) + ".")
    lines += ["", f"Oracle gain: original {gains['original']:.2f}%; stress {gains['stress']:.2f}%.",
              "A gain is measured against a fair 50/50 choice on exactly the same boards.",
              "Averaging is orientation-invariant by construction. B's zero orientation advantage is expected, not a discovery.",
              "Neither method changes puzzle content in this experiment. These scores do not establish harder puzzles,",
              "human difficulty, or an improvement to the full reverse-move PPO generator.",
              "Both conditions use both precomputed scores. Training update counts match; no query-efficiency claim is made.",
              "The exact pair mean is used as the PPO baseline; there is no learned value head in this one-step diagnostic.",
              "Search-capped pairs are excluded jointly from both conditions and graders; coverage is reported above.",
              "Validation layouts are new and separate from training. Test layouts were reserved and never scored.",
              "Three seeds share the same corpus; this is not three independent datasets or a significance test.",
              "The solver rule was chosen after a separate 256-puzzle development pilot; all final validation samples are retained."]
    for setting in ("single", "mirror"):
        selected = [r for r in curves if r["split"] == "train" and r["setting"] == setting
                    and int(r["update"]) == summary["config"]["updates"]]
        values = [100 * float(r["stress_bonus"]) / float(r["stress_average"]) for r in selected]
        stats[setting]["training_gain_percent"] = values
        lines.append(f"{setting}, training stress gain: mean {np.mean(values):.2f}%; seeds " +
                     ", ".join(f"{v:.2f}%" for v in values) + ".")
    (out / "findings.txt").write_text("\n".join(lines) + "\n")
    (out / "plot_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/mirror_stress"))
    args = parser.parse_args()
    main(args.root, args.out)
