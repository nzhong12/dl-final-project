"""does training on more rooms shrink the gap between training rooms and new rooms?

trains generator A (single A* score) on the first 8, 32 or 128 training rooms of one
fixed layout pool, then scores the final checkpoint on its own training rooms and on
32 validation rooms that are identical for every condition.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

import torch

from board import REVERSE_ACTIONS, parse_board, puzzle_key
from evaluate_transfer import generate, score
from train import Generator

GRADERS = ("train_astar", "alternate_astar", "fifo_astar", "bfs")


def evaluate(model, rooms, cap, steps, seed, replicates):
    rows = []
    for item in rooms:
        rng = torch.Generator().manual_seed(10000000000 * (seed + 1) + item["seed"])
        noise = -torch.empty(steps, replicates, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
        for board in generate(model, parse_board(item["board"]), noise):
            rows.append({"key": puzzle_key(board), **score(board, cap)})
    out = {"count": len(rows), "unique": len({r["key"] for r in rows}),
           "already_solved": mean(r["shortest_moves"] == 0 for r in rows)}
    for g in GRADERS:
        done = [r[g] for r in rows if r[g + "_status"] == "solved"]
        out[g] = mean(done) if done else None
        out[g + "_completed"] = len(done)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pool", type=int, default=128, help="layouts per split in the shared pool")
    parser.add_argument("--layout-seed", type=int, default=7)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--eval-rooms", type=int, default=32)
    parser.add_argument("--replicates", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    results = []
    for seed in args.seeds:
        for size in args.sizes:
            run = args.out / f"rooms{size}-seed{seed}"
            if not (run / f"generator_{args.updates:04d}.pt").exists():
                subprocess.run([sys.executable, "train.py", "--setting", "single", "--out", str(run),
                                "--seed", str(seed), "--layout-seed", str(args.layout_seed),
                                "--layouts", str(args.pool), "--train-layouts", str(size),
                                "--updates", str(args.updates)], check=True, stdout=subprocess.DEVNULL)
            saved = torch.load(run / f"generator_{args.updates:04d}.pt", map_location="cpu", weights_only=True)
            cfg = saved["config"]
            pools = json.loads((run / "layouts.json").read_text())
            model = Generator(cfg["size"])
            model.load_state_dict(saved["model"])
            model.eval()
            valid = pools["valid"][:args.eval_rooms]
            train = pools["train"][:args.eval_rooms]
            row = {"seed": seed, "train_rooms": size,
                   "train_split": evaluate(model, train, cfg["max_expansions"], cfg["steps"], seed, args.replicates),
                   "valid_split": evaluate(model, valid, cfg["max_expansions"], cfg["steps"], seed, args.replicates),
                   "random_valid": evaluate(None, valid, cfg["max_expansions"], cfg["steps"], seed, args.replicates)}
            results.append(row)
            print(json.dumps({"seed": seed, "rooms": size, "train_bfs": row["train_split"]["bfs"],
                              "valid_bfs": row["valid_split"]["bfs"], "random_bfs": row["random_valid"]["bfs"]}),
                  flush=True)
            (args.out / f"summary-{'-'.join(map(str, args.seeds))}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
