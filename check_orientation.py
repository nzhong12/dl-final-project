"""compare early and final policies on the same training layouts."""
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
def effort(board):
    result = solve(board, order="LURD", max_expansions=10000)
    assert result.status == "solved"
    return result.expanded


def run(root, seed):
    torch.set_num_threads(1)
    run_dir = root / f"single-{seed}"
    starts = json.loads((run_dir / "layouts.json").read_text())["train"]
    with (root / f"orientation-train-{seed}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["update","layout","rollout","original","reflection"])
        for step in (1, 100):
            checkpoint = torch.load(run_dir / f"generator_{step:04d}.pt", weights_only=True)
            model = Generator(checkpoint["config"]["size"])
            model.load_state_dict(checkpoint["model"])
            all_a, all_b = [], []
            for item in starts:
                rng = torch.Generator().manual_seed(10000000000*(seed+1) + item["seed"])
                noise = -torch.empty(60,16,len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
                for rep, board in enumerate(generate(model.eval(), parse_board(item["board"]), noise)):
                    a,b = effort(board), effort(mirror(board))
                    all_a.append(a)
                    all_b.append(b)
                    writer.writerow([step,item["layout_id"],rep,a,b])
            print(seed, step, mean(all_a), mean(all_b), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.root, args.seed)
