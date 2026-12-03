import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from board import layout_key, mirror, mirror_moves, puzzle_key, render, replay
from generate import make_solved_board, random_puzzle
from solve import solve


def make_pools(seed, count, size, boxes, walls):
    rng = random.Random(seed)
    pools = {"train": [], "valid": [], "test": []}
    seen = set() # shared across all three splits
    for split in pools:
        attempts = 0
        while len(pools[split]) < count:
            attempts += 1
            if attempts > 10000:
                raise ValueError("not enough distinct layouts; reduce layouts or increase board size")
            board_seed = rng.randrange(2**32)
            board = make_solved_board(board_seed, size, boxes, walls)
            key = layout_key(board)
            if key in seen:
                continue
            seen.add(key)
            pools[split].append({"seed": board_seed, "board": render(board),
                                 "layout_id": hashlib.sha256(key.encode()).hexdigest()[:16]})
    return pools


def main():
    parser = argparse.ArgumentParser(description="random reverse generation baseline, no learned model yet")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument("--walls", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--layouts", type=int, default=8, help="layouts per split")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--max-expansions", type=int, default=10000)
    parser.add_argument("--tie-break", choices=["low_h", "fifo"], default="low_h")
    parser.add_argument("--out", type=Path, default=Path("results/random_seed7"))
    args = parser.parse_args()
    if args.count < 1 or args.layouts < 1 or args.steps < 0:
        parser.error("count/layouts must be positive and steps must be nonnegative")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output folder is not empty; pick a fresh --out")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    pools = make_pools(args.seed, args.layouts, args.size, args.boxes, args.walls)
    (args.out / "layouts.json").write_text(json.dumps(pools, indent=2) + "\n")
    rows, unique = [], set()
    rng = random.Random(args.seed + 1)

    with (args.out / "puzzles.jsonl").open("w") as puzzle_file:
        for i in range(args.count):
            item = pools[args.split][i % args.layouts]
            start = make_solved_board(item["seed"], args.size, args.boxes, args.walls)
            action_seed = rng.randrange(2**32)
            puzzle = random_puzzle(start, args.steps, action_seed)
            board = puzzle.board
            reflected = mirror(board)
            if not replay(reflected, mirror_moves(puzzle.solution)).solved:
                raise AssertionError("mirror certificate failed")
            unique.add(puzzle_key(board))
            # score the same puzzle with each grader
            searches = {
                "astar_train": solve(board, order="LURD", max_expansions=args.max_expansions, tie_break=args.tie_break),
                "astar_mirror": solve(reflected, order="LURD", max_expansions=args.max_expansions, tie_break=args.tie_break),
                "astar_other": solve(board, order="RDLU", max_expansions=args.max_expansions, tie_break=args.tie_break),
                "bfs": solve(board, method="bfs", order="URDL", max_expansions=args.max_expansions),
            }
            for result in searches.values():
                if result.status == "solved":
                    target = reflected if result is searches["astar_mirror"] else board
                    if not replay(target, result.solution).solved:
                        raise AssertionError("solver returned a bad solution")

            a, b = searches["astar_train"], searches["astar_mirror"]
            paired = a.status == b.status == "solved"
            row = {"puzzle": i, "layout_id": item["layout_id"], "action_seed": action_seed,
                   "already_solved": board.solved, "pulls": puzzle.pulls,
                   "reverse_steps": len(puzzle.reverse_actions),
                   "single_reward": float(a.expanded) if a.status == "solved" else 0.0,
                   "mirror_reward": (a.expanded + b.expanded) / 2 if paired else 0.0,
                   "mirror_gap": abs(a.expanded - b.expanded) if paired else None}
            for name, result in searches.items():
                row[name + "_status"] = result.status
                row[name + "_expanded"] = result.expanded
                row[name + "_seconds"] = result.seconds
                row[name + "_solution_length"] = len(result.solution) if result.solution is not None else None
            rows.append(row)
            puzzle_file.write(json.dumps({"puzzle": i, "layout_id": item["layout_id"],
                                         "board": render(board), "solution": puzzle.solution,
                                         "reverse_actions": puzzle.reverse_actions,
                                         "solvers": {k: asdict(v) for k, v in searches.items()}}) + "\n")
            if (i + 1) % 20 == 0 or i + 1 == args.count:
                print(f"checked {i + 1}/{args.count} puzzles", flush=True)

    with (args.out / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    seconds = time.perf_counter() - started
    summary = {
        "kind": "random baseline, not PPO results", "config": {**vars(args), "out": str(args.out)},
        "python": platform.python_version(), "platform": platform.platform(),
        "puzzles": len(rows), "seconds": seconds, "puzzles_per_second": len(rows) / seconds,
        "certificates_verified": len(rows), "unique_up_to_horizontal_mirror": len(unique),
        "already_solved_fraction": sum(r["already_solved"] for r in rows) / len(rows),
        "mean_pulls": statistics.mean(r["pulls"] for r in rows), "solvers": {},
    }
    # capped runs stay in the counts, but not the solved median
    for name in searches:
        solved = [r for r in rows if r[name + "_status"] == "solved"]
        summary["solvers"][name] = {
            "solved": len(solved), "node_limit": sum(r[name + "_status"] == "node_limit" for r in rows),
            "median_expanded_solved_only": statistics.median(r[name + "_expanded"] for r in solved) if solved else None,
            "total_expanded": sum(r[name + "_expanded"] for r in rows),
            "seconds": sum(r[name + "_seconds"] for r in rows),
        }
    nontrivial_pairs = [r for r in rows if not r["already_solved"] and r["mirror_gap"] is not None]
    summary["nontrivial_pairs_with_different_mirror_counts"] = sum(r["mirror_gap"] > 0 for r in nontrivial_pairs)
    summary["nontrivial_pairs"] = len(nontrivial_pairs)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
