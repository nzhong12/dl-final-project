"""Plain-language plots for the full-generator greedy experiment."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from board import mirror, parse_board
from plot_mirror_stress import BLUE, ORANGE, GRAY, draw_board


def save(fig, out, name, note):
    fig.text(.06, .035, note, fontsize=10, color="#475569")
    fig.savefig(out / (name + ".png"), dpi=180, facecolor="white")
    fig.savefig(out / (name + ".pdf"), facecolor="white")
    plt.close(fig)


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "summary.json").read_text())
    cfg = json.loads((root / "experiment.json").read_text())
    baseline = summary[0]
    groups = {s: [r for r in summary if r["setting"] == s] for s in ("single", "mirror")}
    final = {s: rows[-1] for s, rows in groups.items()}
    half = next(r for r in groups["mirror"] if r["update"] == 50)
    footer = f"Full CNN + PPO generator | 7x7, two boxes | one training seed | {baseline['count']} validation samples per checkpoint"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(left=.09, right=.96, bottom=.22, top=.77, wspace=.35)
    fig.suptitle("How much does orientation change search effort?", fontsize=18, y=.96)
    for ax, key, title, ylabel in (
        (axes[0], "oracle_gain", "Best possible gain from choosing orientation", "Gain over a random orientation (%)"),
        (axes[1], "max_gap", "Largest mirror difference in this sample", "Difference in states searched")):
        values = [baseline[f"{name}_{key}"] * (100 if key == "oracle_gain" else 1) for name in ("astar", "greedy")]
        ax.bar(["Original A*", "Greedy search"], values, color=[GRAY, BLUE], width=.55)
        ax.set(title=title, ylabel=ylabel, ylim=(0, max(values) * 1.25))
        for i, value in enumerate(values):
            ax.text(i, value + max(values) * .03, f"{value:.1f}" + ("%" if key == "oracle_gain" else ""),
                    ha="center", fontsize=16, fontweight="bold")
    save(fig, out, "01_mirror_sensitivity", footer +
         "\nMeasured on the same random puzzles before training. The best-choice bound is an oracle, not a learned score.")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=.08, right=.97, bottom=.16, top=.85, hspace=.5, wspace=.25)
    fig.suptitle("Does learning carry over to new puzzles and other solvers?", fontsize=18, y=.96)
    for ax, setting, label, color in zip(axes[0], ("single", "mirror"), ("A: single reward", "B: mirror average"), (BLUE, ORANGE)):
        logs = [json.loads(line) for line in (root / setting / "metrics.jsonl").read_text().splitlines()]
        smooth = [np.mean([r["mean_reward"] for r in logs[max(0, i-9):i+1]]) for i in range(len(logs))]
        ax.plot([r["update"] for r in logs], smooth, color=color, label="Training reward (10-update mean)")
        rows = groups[setting]
        ax.plot([r["update"] for r in rows], [r["reward"] for r in rows], "o--", color=GRAY, label="Reward on new layouts")
        ax.set(title=label, xlabel="PPO updates", ylabel="Greedy reward", ylim=(0, None))
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=.15)
    for ax, name, title in zip(axes[1], ("astar", "bfs"), ("Transfer to original A*", "Transfer to BFS")):
        for setting, label, color in (("single", "A", BLUE), ("mirror", "B", ORANGE)):
            rows = groups[setting]
            ax.plot([r["update"] for r in rows], [r[name] for r in rows], "o-", color=color, label=label)
        ax.axhline(baseline[name], linestyle="--", color=GRAY, label="Random generator")
        ax.set(title=title, xlabel="PPO updates", ylabel="States searched on new layouts", ylim=(0, None))
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=.15)
    save(fig, out, "02_learning_and_transfer", footer +
         "\nReward uses the actual scoring rule, including zero for capped searches. Transfer means include completed searches only.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3))
    fig.subplots_adjust(left=.06, right=.97, bottom=.22, top=.77, wspace=.3)
    fig.suptitle("What kinds of puzzles are the generators making?", fontsize=19, y=.96)
    for ax, key, title, ylabel in zip(axes, ("shortest_moves", "unique", "trivial_fraction"),
                                     ("Solution length", "Different puzzles", "Already solved outputs"),
                                     ("Shortest number of moves", "Unique puzzles (mirrors count once)", "Already solved (%)")):
        scale = 100 if key == "trivial_fraction" else 1
        for setting, label, color in (("single", "A", BLUE), ("mirror", "B", ORANGE)):
            rows = groups[setting]
            ax.plot([r["update"] for r in rows], [r[key] * scale for r in rows], "o-", color=color, label=label)
        ax.axhline(baseline[key] * scale, color=GRAY, linestyle="--", label="Random generator")
        ax.set(title=title, xlabel="PPO updates", ylabel=ylabel, ylim=(0, None))
        ax.grid(axis="y", alpha=.15)
        ax.legend(fontsize=9)
    save(fig, out, "03_puzzle_quality", footer +
         "\nShortest lengths come from A*/BFS, not greedy. Different puzzles can require different amounts of search.")

    with (root / "scores.csv").open() as file:
        rows = list(csv.DictReader(file))
    candidates = [r for r in rows if r["setting"] in ("single", "mirror") and r["update"] == "100"
                  and r["greedy_status"] == r["greedy_mirror_status"] == "solved"]
    example = max(candidates, key=lambda r: abs(int(r["greedy"]) - int(r["greedy_mirror"])))
    board = parse_board(example["board"])
    a, b = int(example["greedy"]), int(example["greedy_mirror"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    fig.subplots_adjust(left=.08, right=.92, bottom=.22, top=.77, wspace=.25)
    fig.suptitle("A generated puzzle and its mirror", fontsize=21, y=.96)
    draw_board(axes[0], board, f"Greedy: {a:,} states searched")
    draw_board(axes[1], mirror(board), f"Greedy: {b:,} states searched")
    save(fig, out, "04_real_mirror_example",
         f"Largest absolute greedy mirror gap among final A/B validation outputs; illustration, not a typical puzzle.\n"
         f"Generated by {'A' if example['setting'] == 'single' else 'B'} | A*/BFS shortest length: {example['shortest_moves']} moves | "
         f"Mirror-averaged reward: {(a+b)/2:,.1f} | Blue: player; orange: box; green: goal")
    (out / "example.json").write_text(json.dumps(example, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=.08, right=.97, bottom=.23, top=.77, wspace=.3)
    fig.suptitle("How much of the score depends on orientation?", fontsize=20, y=.96)
    for setting, label, color in (("single", "A", BLUE), ("mirror", "B", ORANGE)):
        part = groups[setting]
        axes[0].plot([r["update"] for r in part], [r["greedy_bonus"] for r in part], "o-", color=color, label=label)
    axes[0].axhline(0, color=GRAY, linewidth=1)
    axes[0].set(title="Orientation bonus on new layouts", xlabel="PPO updates", ylabel="Emitted score minus mirror average")
    axes[0].legend()
    positions = np.arange(2)
    axes[1].bar(positions - .18, [final[s]["greedy"] for s in ("single", "mirror")], .36, color=BLUE, label="Emitted puzzle score")
    axes[1].bar(positions + .18, [final[s]["greedy_pair_mean"] for s in ("single", "mirror")], .36, color=GRAY, label="Average of both orientations")
    axes[1].set(xticks=positions, xticklabels=["A", "B"], title="Final checkpoint", ylabel="Greedy states searched")
    axes[1].legend(fontsize=9)
    save(fig, out, "05_orientation_bonus", footer +
         "\nA large average bonus can come from a few layouts. Per-layout contributions are reported in findings.txt.")

    lines = ["Full-generator experiment with greedy rewards", "",
             "We kept the full CNN + PPO puzzle generator and changed its training grader to greedy search.",
             "Greedy prioritizes estimated distance to the goals. No left-biased tie rule or orientation selector is used.",
             f"One seed ({cfg['seed']}), 32 train layouts, 32 validation layouts, 100 updates, 3200 puzzles per condition.",
             "Final test layouts remain untouched. This is a pilot, not a multi-seed conclusion.", "",
             "Mirror sensitivity before training (same random puzzles):"]
    for name in ("astar", "greedy"):
        lines.append(f"{name}: {baseline[name+'_pairs']}/{baseline['count']} completed pairs; "
                     f"mean absolute gap {baseline[name+'_absolute_gap']:.2f}, maximum {baseline[name+'_max_gap']}; "
                     f"mean per-puzzle relative gap {100*baseline[name+'_relative_gap']:.2f}% on nontrivial pairs; "
                     f"oracle selection gain {100*baseline[name+'_oracle_gain']:.2f}%.")
    lines += ["", "Final and matched-call comparisons:",
              "Condition | greedy pair mean | other-order greedy | A* | BFS | shortest moves | unique | trivial | reward calls"]
    for label, r in (("Random", baseline), ("A100", final["single"]), ("B100", final["mirror"]), ("B50", half)):
        lines.append(f"{label} | {r['greedy_pair_mean']:.2f} | {r['greedy_other']:.2f} | {r['astar']:.2f} | "
                     f"{r['bfs']:.2f} | {r['shortest_moves']:.2f} | {r['unique']} | {100*r['trivial_fraction']:.1f}% | "
                     f"{r.get('solver_calls', 0)}")
        lines.append(f"  Completion: greedy pairs {r['greedy_pairs']}/{r['count']}, "
                     f"A* {r['astar_completed']}/{r['count']}, BFS {r['bfs_completed']}/{r['count']}.")
    lines += ["", "A100/B100 match training episodes; B makes twice as many reward calls.",
              "A100/B50 match reward calls; they have different numbers of episodes and PPO updates.",
              "All plotted checkpoints are shown. The final checkpoint was fixed at update 100, not selected for a winning result.",
              "Higher search counts mean more work for that solver, not necessarily greater human difficulty.",
              "A/B generate different puzzles; compare length, diversity and completion alongside effort.",
              "Greedy can return longer-than-optimal solutions; only A*/BFS supply the shortest-length metric.",
              "Relative mirror gap = abs(E - E_mirror) / pair mean. Oracle gain = mean(max(E,E_mirror))/mean(pair mean)-1.",
              "These are different statistics; a large individual gap does not establish a large average benefit.",
              "Raw boards, all statuses, counts, configs, logs and checkpoints are saved in the experiment folder."]
    lines += ["", "Orientation bonus at the final checkpoint:"]
    for setting in ("single", "mirror"):
        part = [r for r in candidates if r["setting"] == setting]
        contributions = defaultdict(float)
        for row in part:
            contributions[row["layout"]] += (int(row["greedy"]) - int(row["greedy_mirror"])) / (2 * len(part))
        lines.append(f"{setting}: mean bonus {final[setting]['greedy_bonus']:.3f} states; "
                     f"largest single-layout contribution {max(contributions.values()):.3f} states.")
    lines += [f"Largest final mirror gap example: {a} versus {b} searches; {example['shortest_moves']} optimal moves.",
              "Compare the largest layout contribution with the total bonus before interpreting it as a broad effect.",
              "More independent training seeds are needed before attributing these differences to reward averaging."]
    (out / "findings.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/greedy_7x7"))
    args = parser.parse_args()
    main(args.root, args.out)
