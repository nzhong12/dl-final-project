"""summarize the ablation: one table, matched changes against the default, and one figure."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import Generator

FIELDS = ("real_puzzles", "unique", "solved_start_pct", "bfs_real", "bfs_mean", "bfs_median", "bfs_caps")
RAMP = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96")  # light to dark, one per entropy bonus
OTHER = "#f47230"  # the encoder change is a different kind of knob
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def score(rows):
    """real puzzles are distinct boards that still need at least one push."""
    bfs = [int(r["bfs"]) for r in rows]
    real = [int(r["bfs"]) for r in rows if r["already_solved"] == "0"]
    return {"real_puzzles": len({r["key"] for r in rows if r["already_solved"] == "0"}),
            "unique": len({r["key"] for r in rows}),
            "solved_start_pct": 100 * mean(int(r["already_solved"]) for r in rows),
            "bfs_real": mean(real) if real else 0,
            "bfs_mean": mean(bfs), "bfs_median": median(bfs),
            "bfs_caps": sum(r["status"] != "solved" for r in rows)}


def training(run, last=10):
    """policy entropy and reward averaged over the last few updates."""
    lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return ([line["entropy"] for line in lines],
            mean(line["entropy"] for line in lines[-last:]), mean(line["mean_reward"] for line in lines[-last:]))


def spread(values, digits=1):
    se = stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0
    return f"{mean(values):.{digits}f} ± {se:.{digits}f}"


def summarize(root, out, baseline):
    groups, conditions, arches = defaultdict(list), [], {}
    seeds = sorted(int(path.stem.split("-")[1]) for path in root.glob("eval-*.csv"))
    if not seeds:
        raise ValueError(f"no eval-<seed>.csv files in {root}")
    for seed in seeds:
        with (root / f"eval-{seed}.csv").open() as f:
            for row in csv.DictReader(f):
                groups[row["condition"], int(row["update"]), seed].append(row)
                if row["condition"] not in conditions:
                    conditions.append(row["condition"])
                arches[row["condition"]] = (row["arch"], float(row["entropy_coef"]))
    if baseline not in conditions:
        raise ValueError(f"baseline {baseline} is not one of {conditions}")
    updates = sorted({update for _, update, _ in groups})
    final = updates[-1]

    metrics, paired = {}, None
    for key, rows in groups.items():
        ids = {(r["room"], r["draw"]) for r in rows}
        paired = paired or ids
        if ids != paired or len(ids) != len(rows):
            raise ValueError(f"{key} was not scored on the same rooms and draws")
        metrics[key] = score(rows)
    curves, train = {}, {}
    for c in conditions:
        for seed in seeds:
            curve, entropy, reward = training(root / f"{c}-seed{seed}")
            curves[c, seed], train[c, seed] = curve, (entropy, reward)

    out.mkdir(parents=True, exist_ok=True)
    with (out / "per-seed.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["condition", "arch", "entropy_coef", "update", "seed", *FIELDS, "train_entropy", "train_reward"])
        for c in conditions:
            for update in updates:
                for seed in seeds:
                    writer.writerow([c, *arches[c], update, seed, *metrics[c, update, seed].values(), *train[c, seed]])

    def series(c, field, update=final):
        return [metrics[c, update, s][field] for s in seeds]

    weights = {arch: sum(p.numel() for p in Generator(7, arch).parameters()) for arch in ("cnn", "mlp")}
    draws = len(paired)
    lines = ["# Ablation: one knob at a time on the mirror generator", "",
             f"**Default run.** `{baseline}`: cnn encoder, entropy bonus 0.01, mirror reward, {final} PPO updates.", "",
             "**What we changed, one knob at a time.**",
             "- *Entropy bonus* (regularization): how much PPO is paid for keeping its move choices random. "
             "Too little and the generator can collapse onto a few favorite puzzles.",
             f"- *Encoder* (architecture): `mlp` sees the same board flattened into a list, with no convolutions "
             f"and about as many weights ({weights['mlp']:,} vs {weights['cnn']:,} for the cnn).", "",
             "**What stayed the same.** Reward, training rooms, number of updates, rollout length, optimizer, "
             f"seeds ({', '.join(map(str, seeds))}), and the evaluation rooms and random draws.", "",
             f"**What we measured** on 32 rooms that no run trained on, with the same 16 draws per room ({draws} puzzles per run):",
             "- *Policy entropy*: how random the policy was over the last 10 training updates. This checks the knob did something.",
             "- *Training reward*: mean reward over the last 10 updates.",
             "- *Real puzzles*: distinct boards that still need a push. Higher means more variety. Mirrors count as repeats.",
             "- *Already solved*: draws where the generator handed back a finished board. Lower is better.",
             "- *BFS effort*: expansions breadth first search needs, a stand in for difficulty. Higher means harder. "
             "We report it on the real puzzles only, because already solved boards cost nothing and would drag it down, "
             "and over all draws to match the earlier study.", "",
             f"## Results at update {final}", "",
             "| Condition | Encoder | Entropy bonus | Policy entropy | Training reward | Real puzzles | Already solved "
             "| BFS, real puzzles | BFS, all draws |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conditions:
        name = f"**{c}** (default)" if c == baseline else c
        lines.append(f"| {name} | {arches[c][0]} | {arches[c][1]:g} | {spread([train[c, s][0] for s in seeds], 2)} | "
                     f"{spread([train[c, s][1] for s in seeds])} | {spread(series(c, 'real_puzzles'))} | "
                     f"{spread(series(c, 'solved_start_pct'))}% | {spread(series(c, 'bfs_real'))} | "
                     f"{spread(series(c, 'bfs_mean'))} |")
    lines += ["", f"Cells are means ± standard errors over {len(seeds)} training seeds. "
              f"BFS caps at {final}: {sum(sum(series(c, 'bfs_caps')) for c in conditions)} across all runs.", "",
              f"For reference, the default run after update {updates[0]} gives {spread(series(baseline, 'real_puzzles', updates[0]))} "
              f"real puzzles and {spread(series(baseline, 'solved_start_pct', updates[0]))}% already solved.", "",
              f"## Matched changes from the default at update {final}", "",
              "Same seed, same rooms, same draws, so each difference comes from the knob and the training it caused.", "",
              "| Condition | Real puzzles, by seed | Seeds up | BFS on real puzzles, by seed | Seeds up |",
              "|---|---|---:|---|---:|"]
    for c in conditions:
        if c == baseline:
            continue
        cells = []
        for field in ("real_puzzles", "bfs_real"):
            deltas = [x - y for x, y in zip(series(c, field), series(baseline, field))]
            cells += [", ".join(f"{d:+.0f}" for d in deltas), f"{sum(d > 0 for d in deltas)} of {len(deltas)}"]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "## Reproduction", "",
              "From the repository root, with PyTorch and Matplotlib installed, choose a new results directory and run:", "",
              "```sh", f"for seed in {' '.join(map(str, seeds))}; do",
              f"  for weight in {' '.join(c for c in conditions if arches[c][0] == 'cnn')}; do",
              "    python train.py --setting mirror --seed \"$seed\" --entropy-coef \"$weight\" --layouts 32 "
              f"--updates {final} --out \"results/ablation-repeat/$weight-seed$seed\"",
              "  done",
              "  python train.py --setting mirror --seed \"$seed\" --arch mlp --layouts 32 "
              f"--updates {final} --out \"results/ablation-repeat/mlp-seed$seed\"",
              f"  python evaluate_ablation.py results/ablation-repeat --seed \"$seed\" --conditions {' '.join(conditions)}",
              "done", "python summarize_ablation.py results/ablation-repeat results/ablation-repeat/report", "```", "",
              "Runs trained on different machines do not give identical puzzles, so train every condition on one machine."]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    plot(out, conditions, arches, seeds, curves, series, baseline, updates)


def plot(out, conditions, arches, seeds, curves, series, baseline, updates, smooth=5):
    final = updates[-1]
    doses = iter(RAMP)
    colors = {c: next(doses) if arches[c][0] == "cnn" else OTHER for c in conditions}
    labels = {c: (f"{arches[c][1]:g}" if arches[c][0] == "cnn" else "MLP") + ("\n(default)" if c == baseline else "")
              for c in conditions}
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8))
    ax = axes[0, 0]
    for c in conditions:
        average = [mean(curves[c, s][i] for s in seeds) for i in range(len(curves[c, seeds[0]]))]
        smoothed = [mean(average[max(0, i - smooth + 1):i + 1]) for i in range(len(average))]  # trailing average
        ax.plot(range(1, len(smoothed) + 1), smoothed, color=colors[c], linewidth=2, label=labels[c].replace("\n", " "))
    ax.set_title("A. How random the policy stays while training", loc="left")
    ax.set_xlabel("PPO update")
    ax.set_ylabel(f"policy entropy (nats, {smooth}-update average)")
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.35 * (high - low))  # headroom so the legend sits above the lines
    ax.legend(title="entropy bonus / encoder", frameon=False, fontsize=8, title_fontsize=8, ncol=3, loc="upper right")
    panels = (("real_puzzles", "B. Real puzzles per 512 draws (higher = more variety)", "distinct unsolved boards"),
              ("solved_start_pct", "C. Already solved boards (lower = better)", "% of draws"),
              ("bfs_real", "D. Search effort on real puzzles (higher = harder)", "mean BFS expansions"))
    for ax, (field, title, ylabel) in zip(axes.flat[1:], panels):
        for x, c in enumerate(conditions):
            values = series(c, field)
            ax.scatter([x] * len(values), values, s=22, color=colors[c], alpha=0.45, edgecolors="none", zorder=2)
            ax.plot([x - 0.28, x + 0.28], [mean(values)] * 2, color=colors[c], linewidth=3,
                    solid_capstyle="round", zorder=3)
        ax.set_xticks(range(len(conditions)), [labels[c] for c in conditions])
        if field == "real_puzzles":  # how much variety there was before training narrowed it
            start = mean(series(baseline, field, updates[0]))
            ax.axhline(start, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            ax.text(-0.4, start + 4, f"default after update {updates[0]}", color=MUTED, fontsize=8, va="bottom")
        if any(arches[c][0] != "cnn" for c in conditions):  # keep the encoder knob apart from the doses
            split = sum(arches[c][0] == "cnn" for c in conditions) - 0.5
            ax.axvline(split, color=GRID, linewidth=1.5, zorder=1)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("entropy bonus  |  encoder")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"Mirror generator ablation at update {final}: dots are seeds, bars are seed means",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder with the runs and eval-<seed>.csv files")
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", default="0.01", help="condition the others are compared against")
    args = parser.parse_args()
    summarize(args.root, args.out, args.baseline)
