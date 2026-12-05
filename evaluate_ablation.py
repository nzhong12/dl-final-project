"""evaluate every ablation run on 32 new 7x7 rooms with the same random draws."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import torch

from board import REVERSE_ACTIONS, parse_board, puzzle_key
from evaluate_transfer import generate
from pilot import make_pools
from solve import solve
from train import Generator

KNOBS = ("entropy_coef", "arch")  # the only settings allowed to differ between runs


@lru_cache(maxsize=4096)
def search(board):
    return solve(board, method="bfs", order="URDL", max_expansions=10000)


def new_rooms(count):
    """rooms whose layouts are in none of the 7x7 train, validation or test splits."""
    reference = make_pools(7, 32, 7, 2, 4)
    used = {room["layout_id"] for rooms in reference.values() for room in rooms}
    rooms = [room for room in make_pools(65537, 64, 7, 2, 4)["test"] if room["layout_id"] not in used]
    if len(rooms) < count:
        raise ValueError("not enough new rooms")
    return reference, rooms[:count]


def evaluate(root, seed, conditions, updates, rooms=32, draws=16):
    torch.set_num_threads(1)
    reference, rooms = new_rooms(rooms)
    path = root / f"eval-{seed}.csv"
    if path.exists():
        raise FileExistsError(path)
    shared = None
    with path.with_suffix(".tmp").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "condition", "arch", "entropy_coef", "update", "room", "draw", "key",
                         "already_solved", "bfs", "status"])
        for condition in conditions:
            run = root / f"{condition}-seed{seed}"
            if json.loads((run / "layouts.json").read_text()) != reference:
                raise ValueError(f"{run} was not trained on the shared 7x7 layouts")
            for update in updates:
                ckpt = torch.load(run / f"generator_{update:04d}.pt", weights_only=True)
                cfg = {"arch": "cnn", **ckpt["config"]}  # runs from before --arch were all cnn
                rest = {k: v for k, v in cfg.items() if k not in KNOBS and k != "out"}
                shared = shared or rest
                if rest != shared or cfg["seed"] != seed or ckpt["update"] != update:
                    raise ValueError(f"{run} changes more than {', '.join(KNOBS)}")
                model = Generator(cfg["size"], cfg["arch"])
                model.load_state_dict(ckpt["model"])
                model.eval()
                for room in rooms:
                    start = parse_board(room["board"])
                    # same draws for every run, so runs differ only by their weights
                    rng = torch.Generator().manual_seed(10000000000 + room["seed"])
                    noise = -torch.empty(cfg["steps"], draws, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
                    for i, board in enumerate(generate(model, start, noise)):
                        result = search(board)
                        writer.writerow([seed, condition, cfg["arch"], cfg["entropy_coef"], update, room["layout_id"],
                                         i, puzzle_key(board), int(board.solved), result.expanded, result.status])
            f.flush()
    path.with_suffix(".tmp").rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder of runs named <condition>-seed<seed>")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--conditions", nargs="+", required=True, help="e.g. 0 0.01 0.03 0.1 0.3 mlp")
    parser.add_argument("--updates", nargs="+", type=int, default=[1, 80, 100])
    args = parser.parse_args()
    evaluate(args.root, args.seed, args.conditions, args.updates)
