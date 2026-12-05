"""Combine paired greedy-generator runs without selecting a winning seed."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(roots, out):
    out.mkdir(parents=True, exist_ok=True)
    records, reference, seeds = [], None, set()
    for root in roots:
        cfg = json.loads((root / "experiment.json").read_text())
        seed = cfg["seed"]
        if seed in seeds:
            raise ValueError("each input must have a different training seed")
        seeds.add(seed)
        design = {k: v for k, v in cfg.items() if k != "seed"}
        if reference is None:
            reference = design
        if design != reference:
            raise ValueError("board settings, layout seed and training budgets must match")
        records.extend({"seed": seed, **r} for r in json.loads((root / "summary.json").read_text()))
    final = [r for r in records if r["update"] == 100]
    metrics = ("greedy_pair_mean", "greedy_other", "astar", "bfs", "shortest_moves",
               "unique", "trivial_fraction", "greedy_bonus")
    # Capped searches remain in completion counts. Means retain each run's
    # completed-search definition; never turn a missing mean into a zero.
    if any(r[m] is None for r in final for m in metrics):
        raise ValueError("a final metric has no completed samples; inspect raw coverage")
    means = {setting: {m: mean(r[m] for r in final if r["setting"] == setting) for m in metrics}
             for setting in ("single", "mirror")}
    wins = {}
    for metric in ("greedy_pair_mean", "greedy_other", "astar", "bfs"):
        wins[metric] = sum(next(r[metric] for r in final if r["seed"] == seed and r["setting"] == "mirror") >
                           next(r[metric] for r in final if r["seed"] == seed and r["setting"] == "single")
                           for seed in seeds)
    matched = [r for r in records if (r["setting"], r["update"]) in (("single", 100), ("mirror", 50))]
    matched_means = {setting: {m: mean(r[m] for r in matched if r["setting"] == setting) for m in metrics}
                     for setting in ("single", "mirror")}
    data = {"seeds": sorted(seeds), "design": reference, "final_by_seed": final,
            "final_means": means, "b_higher_count": wins, "matched_call_means": matched_means}
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    with (out / "final_scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows(final)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.subplots_adjust(left=.07, right=.98, top=.85, bottom=.15, hspace=.5, wspace=.3)
    fig.suptitle(f"Greedy grader: A versus B across {len(seeds)} training seeds", fontsize=21, y=.96)
    panels = [("greedy_pair_mean", "Greedy: average of both orientations", "States searched", 1),
              ("astar", "Transfer to original A*", "States searched", 1),
              ("bfs", "Transfer to BFS", "States searched", 1),
              ("greedy_bonus", "Orientation bonus", "Emitted score minus mirror average", 1),
              ("shortest_moves", "Shortest solution length", "Moves (measured by A*/BFS)", 1),
              ("trivial_fraction", "Already-solved outputs", "Percent", 100)]
    for ax, (metric, title, ylabel, scale) in zip(axes.flat, panels):
        for setting, label, color in (("single", "A: single reward", "#2563eb"),
                                       ("mirror", "B: mirror average", "#e07824")):
            lines = []
            for seed in sorted(seeds):
                rows = [r for r in records if r["seed"] == seed and r["setting"] == setting]
                updates = [r["update"] for r in rows]
                values = [r[metric] * scale for r in rows]
                ax.plot(updates, values, color=color, alpha=.2, linewidth=1)
                lines.append(values)
            ax.plot(updates, np.mean(lines, axis=0), color=color, linewidth=2.5, label=label)
        if metric != "greedy_bonus":
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(0, color="#94a3b8", linewidth=.7)
        ax.set(title=title, xlabel="PPO updates", ylabel=ylabel)
        ax.grid(axis="y", alpha=.15)
        ax.legend(fontsize=8)
    fig.text(.07, .04,
             "Bold = mean; faint = each seed. Same layouts/settings, paired initialization within each seed.\n"
             "Validation only; test layouts untouched. A/B have equal episodes; B uses twice the reward-solver calls.",
             fontsize=10, color="#475569")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"learning_curves.{extension}", dpi=180, facecolor="white")
    plt.close(fig)

    lines = ["Greedy experiment: three-seed follow-up", "",
             "We repeated the full A/B generator experiment with two more training seeds.",
             "The layouts, architecture, training settings and final checkpoint rule stayed the same.",
             "These are validation results. All training seeds are included; final test layouts remain untouched.", "",
             "Final checkpoint, equal episodes (mean across seeds):", "Metric | A | B | B higher in how many seeds?"]
    for metric in metrics:
        lines.append(f"{metric} | {means['single'][metric]:.3f} | {means['mirror'][metric]:.3f} | "
                     + (f"{wins[metric]}/{len(seeds)}" if metric in wins else "—"))
    lines += ["", "Each seed at update 100:", "Seed | A/B greedy pair mean | A/B A* | A/B BFS"]
    for seed in sorted(seeds):
        a, b = [next(r for r in final if r["seed"] == seed and r["setting"] == setting)
                for setting in ("single", "mirror")]
        lines.append(f"{seed} | {a['greedy_pair_mean']:.2f}/{b['greedy_pair_mean']:.2f} | "
                     f"{a['astar']:.2f}/{b['astar']:.2f} | {a['bfs']:.2f}/{b['bfs']:.2f}")
    lines += ["", "Matched reward calls: A100 versus B50 (means across seeds):"]
    for metric in ("greedy_pair_mean", "astar", "bfs"):
        lines.append(f"{metric}: A {matched_means['single'][metric]:.2f}, B {matched_means['mirror'][metric]:.2f}")
    lines += ["", "Completion at the final checkpoint:"]
    for r in final:
        lines.append(f"Seed {r['seed']} {r['setting']}: greedy pairs {r['greedy_pairs']}/{r['count']}, "
                     f"A* {r['astar_completed']}/{r['count']}, BFS {r['bfs_completed']}/{r['count']}.")
    lines += ["", "Three seeds give a more useful stability check, but are not a proof or a significance test.",
              "Different seeds share wall layouts; the faint curves are run variation, not confidence intervals.",
              "Higher search effort is solver-specific. Length, trivial outputs and diversity still matter.",
              "Equal episodes: 3200 per condition per seed; A uses 3200 reward calls and B uses 6400.",
              "Matched calls: A100/B50 both use 3200 calls, but have different training-update counts."]
    (out / "findings.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("figures/greedy_three_seeds"))
    args = parser.parse_args()
    summarize(args.roots, args.out)
