"""One paired 7x7 full-generator experiment with greedy search rewards."""
import argparse
import csv
import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from statistics import mean

import torch

from board import REVERSE_ACTIONS, layout_key, mirror, parse_board, puzzle_key, render, replay
from evaluate_transfer import generate
from pilot import make_pools
from solve import solve
from train import Generator

UPDATES = (0, 20, 40, 50, 60, 80, 100)


@lru_cache(maxsize=16384)
def score(board, cap):
    searches = {
        "greedy": solve(board, method="greedy", max_expansions=cap),
        "greedy_mirror": solve(mirror(board), method="greedy", max_expansions=cap),
        "greedy_other": solve(board, method="greedy", order="RDLU", max_expansions=cap),
        "astar": solve(board, max_expansions=cap),
        "astar_mirror": solve(mirror(board), max_expansions=cap),
        "bfs": solve(board, method="bfs", order="URDL", max_expansions=cap),
    }
    for name, result in searches.items():
        if result.status == "solved":
            target = mirror(board) if name.endswith("mirror") else board
            assert replay(target, result.solution).solved
    # Greedy solution length is deliberately excluded: it is not optimal.
    lengths = {len(searches[name].solution) for name in ("astar", "astar_mirror", "bfs")
               if searches[name].status == "solved"}
    assert len(lengths) <= 1
    return {"shortest_moves": next(iter(lengths), None),
            **{name: result.expanded for name, result in searches.items()},
            **{name + "_status": result.status for name, result in searches.items()}}


def summarize(rows, setting):
    def reward(row):
        names = ("greedy",) if setting == "single" else ("greedy", "greedy_mirror")
        return mean(row[n] for n in names) if all(row[n + "_status"] == "solved" for n in names) else 0.
    stats = {"count": len(rows), "reward": mean(reward(r) for r in rows),
             "unique": len({r["puzzle_key"] for r in rows}),
             "trivial_fraction": mean(r["shortest_moves"] == 0 for r in rows)}
    lengths = [r["shortest_moves"] for r in rows if r["shortest_moves"] is not None]
    stats["shortest_moves"] = mean(lengths) if lengths else None
    for name in ("greedy", "greedy_mirror", "greedy_other", "astar", "astar_mirror", "bfs"):
        complete = [r[name] for r in rows if r[name + "_status"] == "solved"]
        stats[name] = mean(complete) if complete else None
        stats[name + "_completed"] = len(complete)
    for name in ("greedy", "astar"):
        paired = [r for r in rows if r[name + "_status"] == r[name + "_mirror_status"] == "solved"]
        nontrivial = [r for r in paired if r[name] + r[name + "_mirror"] > 0]
        stats[name + "_pairs"] = len(paired)
        for metric in ("pair_mean", "bonus", "absolute_gap", "max_gap", "relative_gap", "oracle_gain"):
            stats[name + "_" + metric] = None
        if paired:
            average = mean((r[name] + r[name + "_mirror"]) / 2 for r in paired)
            stats[name + "_pair_mean"] = average
            stats[name + "_bonus"] = mean((r[name] - r[name + "_mirror"]) / 2 for r in paired)
            gaps = [abs(r[name] - r[name + "_mirror"]) for r in paired]
            stats[name + "_absolute_gap"] = mean(gaps)
            stats[name + "_max_gap"] = max(gaps)
            stats[name + "_relative_gap"] = (mean(2 * abs(r[name] - r[name + "_mirror"]) /
                                                      (r[name] + r[name + "_mirror"]) for r in nontrivial)
                                               if nontrivial else 0.)
            stats[name + "_oracle_gain"] = mean(gaps) / (2 * average) if average else 0.
    return stats


def evaluate(model, pools, cfg, setting, update, writer):
    rows = []
    for item in pools["valid"]:
        rng = torch.Generator().manual_seed(10000000000 * (cfg["seed"] + 1) + item["seed"])
        noise = -torch.empty(cfg["steps"], cfg["replicates"], len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
        for rep, board in enumerate(generate(model, parse_board(item["board"]), noise)):
            row = {"setting": setting, "update": update, "layout": item["layout_id"], "rep": rep,
                   "board": render(board), "puzzle_key": puzzle_key(board), **score(board, cfg["max_expansions"])}
            rows.append(row)
    if writer is not None:
        writer.writerows(rows)
    return rows, {"setting": setting, "update": update, **summarize(rows, setting)}


def run(root, seed, layout_seed, replicates):
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cfg = dict(seed=seed, layout_seed=layout_seed, layouts=32, size=7, boxes=2, walls=4,
               steps=60, max_expansions=10000, replicates=replicates, updates=100,
               episodes=32, epochs=4, minibatch=256, grader="greedy")
    (root / "experiment.json").write_text(json.dumps(cfg, indent=2) + "\n")
    pools = make_pools(layout_seed, 32, 7, 2, 4)
    keys = [{layout_key(parse_board(r["board"])) for r in pools[s]} for s in ("train", "valid", "test")]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
    baseline, stats = evaluate(None, pools, cfg, "random", 0, None)
    summaries = [stats]
    (root / "pilot.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Random baseline mirror sensitivity:", json.dumps(stats), flush=True)
    repo = Path(__file__).resolve().parent
    runs = []
    for setting in ("single", "mirror"):
        command = [sys.executable, str(repo / "train.py"), "--setting", setting,
                   "--out", str(root / setting), "--device", "cpu"]
        for name in ("grader", "seed", "layout_seed", "layouts", "size", "boxes", "walls", "steps",
                     "max_expansions", "updates", "episodes", "epochs", "minibatch"):
            command.extend(["--" + name.replace("_", "-"), str(cfg[name])])
        started = time.perf_counter()
        with (root / f"{setting}.log").open("w") as log:
            process = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        runs.append({"setting": setting, "command": command, "seconds": time.perf_counter() - started,
                     "returncode": process.returncode})
        (root / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
        if process.returncode:
            raise RuntimeError(f"training failed; see {setting}.log")
        print(f"finished {setting}: {runs[-1]['seconds']:.1f}s", flush=True)
    initial = [torch.load(root / s / "generator_0000.pt", weights_only=True)["model"]
               for s in ("single", "mirror")]
    assert all(torch.equal(initial[0][k], initial[1][k]) for k in initial[0])
    with (root / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(baseline[0]))
        writer.writeheader()
        writer.writerows(baseline)
        for setting in ("single", "mirror"):
            assert json.loads((root / setting / "layouts.json").read_text()) == pools
            logs = [json.loads(line) for line in (root / setting / "metrics.jsonl").read_text().splitlines()]
            for update in UPDATES:
                checkpoint = torch.load(root / setting / f"generator_{update:04d}.pt", weights_only=True)
                assert checkpoint["config"]["grader"] == "greedy"
                model = Generator(7)
                model.load_state_dict(checkpoint["model"])
                _, stats = evaluate(model.eval(), pools, cfg, setting, update, writer)
                window = [r for r in logs if max(1, update - 9) <= r["update"] <= update]
                stats["training_reward"] = mean(r["mean_reward"] for r in window) if window else None
                stats["solver_calls"] = sum(r["solver_calls"] for r in logs if r["update"] <= update)
                stats["solver_seconds"] = sum(r["solver_seconds"] for r in logs if r["update"] <= update)
                summaries.append(stats)
                file.flush()
                (root / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
                print(f"{setting} update {update}: validation reward {stats['reward']:.1f}, "
                      f"BFS {stats['bfs']:.1f}, greedy pairs {stats['greedy_pairs']}/{stats['count']}", flush=True)
    print("Finished. One seed; validation only. B50 and A100 have matched scoring calls.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout-seed", type=int, default=20261207)
    parser.add_argument("--replicates", type=int, default=16)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    run(args.out.resolve(), args.seed, args.layout_seed, args.replicates)
