"""compare orientation sensitivity for both generators across checkpoints."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean

import torch

from board import REVERSE_ACTIONS, mirror, parse_board
from evaluate_transfer import generate
from solve import solve
from train import Generator


@lru_cache(maxsize=10000)
def effort(board, cap):
    return solve(board, order="LURD", max_expansions=cap)


def orientation_scores(board, cap):
    a, b = effort(board, cap), effort(mirror(board), cap)
    complete = a.status == b.status == "solved"
    return {"original": a.expanded, "reflection": b.expanded,
            "original_status": a.status, "reflection_status": b.status,
            "signed_gap": a.expanded - b.expanded if complete else None,
            "absolute_gap": abs(a.expanded - b.expanded) if complete else None,
            "relative_gap": abs(a.expanded - b.expanded) / max(1, (a.expanded + b.expanded) / 2)
            if complete else None}


def run(root, seed, updates=(1, 100), replicates=16, split="valid"):
    torch.set_num_threads(1)
    output = root / f"orientation-{split}-{seed}.csv"
    if output.exists():
        raise FileExistsError(output)
    writer, reference, summaries = None, None, []
    with output.with_suffix('.tmp').open('x', newline='') as file:
        for setting in ("single", "mirror"):
            run_dir = root / f"{setting}-{seed}"
            pools = json.loads((run_dir / "layouts.json").read_text())
            for step in updates:
                saved = torch.load(run_dir / f"generator_{step:04d}.pt", map_location="cpu", weights_only=True)
                cfg = saved["config"]
                if cfg.get("grader", "astar") != "astar":
                    raise ValueError("Use run_greedy.py for greedy-trained orientation evaluation")
                assert (cfg["setting"], cfg["seed"], saved["update"]) == (setting, seed, step)
                design = (pools, cfg["steps"], cfg["max_expansions"], cfg["size"])
                if reference is None:
                    reference = design
                assert design == reference
                model = Generator(cfg["size"])
                model.load_state_dict(saved["model"])
                rows = []
                for item in pools[split]:
                    rng = torch.Generator().manual_seed(10000000000 * (seed + 1) + item["seed"])
                    noise = -torch.empty(cfg["steps"], replicates, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
                    for rep, board in enumerate(generate(model.eval(), parse_board(item["board"]), noise)):
                        row = {"setting": setting, "update": step, "layout": item["layout_id"], "rollout": rep,
                               **orientation_scores(board, cfg["max_expansions"])}
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                completed = [row for row in rows if row["absolute_gap"] is not None]
                # average absolute gaps too, since opposite signed gaps can cancel out
                stats = {"setting": setting, "update": step, "count": len(rows), "complete_pairs": len(completed),
                         **{f"mean_{key}": mean(r[key] for r in completed) if completed else None
                            for key in ("signed_gap", "absolute_gap", "relative_gap")}}
                summaries.append(stats)
                print(json.dumps(stats), flush=True)
    output.with_suffix('.tmp').replace(output)
    output.with_suffix('.json').write_text(json.dumps({"split": split, "seed": seed, "groups": summaries}, indent=2) + '\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, nargs='+', default=[1, 100])
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    args = parser.parse_args()
    if args.replicates < 1 or min(args.updates) < 1:
        parser.error("replicates and updates must be positive")
    run(args.root, args.seed, args.updates, args.replicates, args.split)
