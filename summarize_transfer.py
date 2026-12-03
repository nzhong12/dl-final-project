"""summarize the held-out scores once all three seeds have finished."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--split", choices=["valid", "test"], default="valid")
args = parser.parse_args()
root = args.root
prefix = "validation" if args.split == "valid" else "heldout"
conditions = ("random", "single_100", "mirror_100", "mirror_50")
graders = ("train_astar", "mirror_astar", "alternate_astar", "bfs", "fifo_astar")
rows = []
keys = defaultdict(set)
for seed in range(3):
    with (root / f"{prefix}-{seed}.csv").open() as f:
        for r in csv.DictReader(f):
            for g in graders:
                r[g] = int(r[g])
            r["seed"] = int(r["seed"])
            r["shortest_moves"] = int(r["shortest_moves"]) if r["shortest_moves"] else None
            key = (r["seed"], r["layout"], int(r["rep"]))
            assert key not in keys[r["condition"]]
            keys[r["condition"]].add(key)
            rows.append(r)
assert all(len(keys[c]) == 1536 and keys[c] == keys["random"] for c in conditions)
layouts = sorted({r["layout"] for r in rows})
assert len(layouts) == 32

def summary(sub):
    lengths = [r["shortest_moves"] for r in sub if r["shortest_moves"] is not None]
    solvers = {}
    for g in graders:
        completed = [r[g] for r in sub if r[g + "_status"] == "solved"]
        solvers[g] = {"mean": mean(completed) if completed else None,
                      "median": median(completed) if completed else None,
                      "completed": len(completed), "completion_fraction": len(completed) / len(sub),
                      "effort_scope": "completed solves only",
                      "status": dict(Counter(r[g + "_status"] for r in sub))}
    return {"n": len(sub), "unique": len({r["puzzle_key"] for r in sub}),
            "trivial": sum(r["shortest_moves"] == 0 for r in sub),
            "shortest_mean_solved": mean(lengths) if lengths else None,
            "solvers": solvers}

report = {c: summary([r for r in rows if r["condition"] == c]) for c in conditions}
report["split"] = args.split
report["seeds"] = {s: {c: summary([r for r in rows if r["condition"] == c and r["seed"] == s])
                        for c in conditions} for s in range(3)}
report["contrasts"] = {}
for treatment, control in [("mirror_100", "single_100"), ("mirror_50", "single_100"),
                            ("single_100", "random"), ("mirror_100", "random")]:
    entry = {}
    for g in ("alternate_astar", "bfs", "fifo_astar"):
        # a capped count is not the effort needed to finish that puzzle
        incomplete = sum(r[g + "_status"] != "solved" for r in rows
                         if r["condition"] in (treatment, control))
        if incomplete:
            entry[g] = {"mean_diff": None, "incomplete_searches": incomplete,
                        "reason": "comparison withheld because some searches did not finish"}
            continue
        by_group = defaultdict(list)
        for r in rows:
            by_group[r["seed"], r["layout"], r["condition"]].append(r[g])
        diff = np.array([[mean(by_group[s, l, treatment]) - mean(by_group[s, l, control])
                          for l in layouts] for s in range(3)])
        by_layout = diff.mean(axis=0)
        rng = np.random.default_rng(2470)
        draws = rng.choice(by_layout, size=(10000, len(layouts)), replace=True).mean(axis=1)
        entry[g] = {"mean_diff": float(diff.mean()), "seed_diffs": diff.mean(axis=1).tolist(),
                    "layout_wins": int(sum(by_layout > 0)), "layout_ties": int(sum(by_layout == 0)),
                    "layout_losses": int(sum(by_layout < 0)),
                    "paired_layout_bootstrap_interval_fixed_seeds": np.quantile(draws, [0.025, 0.975]).tolist()}
    report["contrasts"][treatment + "_vs_" + control] = entry

report["training"] = {}
for s in range(3):
    for c in ("single", "mirror"):
        log = [json.loads(line) for line in (root/f"{c}-{s}"/"metrics.jsonl").read_text().splitlines()]
        assert [r["update"] for r in log] == list(range(1, 101))
        report["training"][f"{c}-{s}"] = {"calls": sum(r["solver_calls"] for r in log),
                                          "first_10_mean_reward": mean(r["mean_reward"] for r in log[:10]),
                                          "last_10_mean_reward": mean(r["mean_reward"] for r in log[-10:])}
(root / f"summary-{args.split}.json").write_text(json.dumps(report, indent=2) + "\n")
