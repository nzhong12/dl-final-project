"""A controlled orientation shortcut, separate from the full PPO generator."""
import argparse
import csv
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from board import encode, mirror, parse_board, render, replay
from generate import random_puzzle
from pilot import make_pools
from solve import solve


class OrientationPolicy(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16 * size * size, 64), nn.ReLU(),
        )
        self.policy = nn.Linear(64, 2)
        # Both conditions start at exactly 50/50, for every puzzle.
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)

    def forward(self, states):
        return Categorical(logits=self.policy(self.encoder(states)))


def action_rewards(counts, setting):
    if setting == "single":
        return counts
    if setting == "mirror":
        return counts.mean(dim=1, keepdim=True).expand_as(counts)
    raise ValueError("setting must be single or mirror")


def make_corpus(args, pools):
    rows = []
    for split in ("train", "valid"):
        for item in pools[split]:
            start = parse_board(item["board"])
            for rep in range(args.replicates):
                puzzle = random_puzzle(start, args.steps, item["seed"] * 1000 + rep)
                board = puzzle.board
                # Random presentation prevents original-orientation artifacts.
                if random.Random(item["seed"] + rep).random() < 0.5:
                    board = mirror(board)
                searches = {}
                for name, rule in (("stress", "left"), ("original", "low_h")):
                    for orientation, target in enumerate((board, mirror(board))):
                        result = solve(target, tie_break=rule, max_expansions=args.max_expansions)
                        if result.status == "solved":
                            assert replay(target, result.solution).solved
                        searches[f"{name}_{orientation}"] = asdict(result)
                lengths = {len(r["solution"]) for r in searches.values()
                           if r["status"] == "solved"}
                assert len(lengths) <= 1
                rows.append({"split": split, "layout": item["layout_id"], "rep": rep,
                             "board": render(board), "already_solved": board.solved,
                             "shortest_moves": next(iter(lengths), None), "searches": searches})
        print(f"scored {split} puzzles", flush=True)
    return rows


def tensors(rows, split):
    # A cap is not an exact effort measurement. Use the same complete pairs for
    # both graders and conditions, and disclose excluded counts in the summary.
    usable = [r for r in rows if r["split"] == split
              and all(s["status"] == "solved" for s in r["searches"].values())]
    if not usable:
        raise ValueError(f"no complete pairs in {split}; raise the search cap")
    states = torch.tensor([encode(parse_board(r["board"])) for r in usable])
    counts = {name: torch.tensor([[r["searches"][f"{name}_{i}"]["expanded"]
                                  for i in (0, 1)] for r in usable], dtype=torch.float32)
              for name in ("stress", "original")}
    return states, counts


@torch.no_grad()
def evaluate(model, data, setting):
    states, counts = data
    probabilities = model(states).probs
    result = {}
    for name, values in counts.items():
        average = values.mean(dim=1)
        emitted = (probabilities * values).sum(dim=1)
        result[name + "_emitted"] = emitted.mean().item()
        result[name + "_average"] = average.mean().item()
        result[name + "_oracle"] = values.max(dim=1).values.mean().item()
        result[name + "_bonus"] = (emitted - average).mean().item()
    result["reward"] = (probabilities * action_rewards(counts["stress"], setting)).sum(1).mean().item()
    result["mirror_probability"] = probabilities[:, 1].mean().item()
    return result


def train_step(model, optimizer, data, setting, batch_size, epochs):
    states, counts = data
    ids = torch.randint(len(states), (batch_size,))
    states, counts = states[ids], counts["stress"][ids]
    # Mirror augmentation uses the already measured pair in reverse order.
    flip = torch.rand(batch_size) < 0.5
    states = states.clone()
    counts = counts.clone()
    states[flip] = states[flip].flip(-1)
    counts[flip] = counts[flip].flip(-1)
    with torch.no_grad():
        old_policy = model(states)
        actions = old_policy.sample()
        old_log_probs = old_policy.log_prob(actions)
        rewards = action_rewards(counts, setting)
        chosen = rewards.gather(1, actions[:, None]).squeeze(1)
        # Exact action-independent baseline for this one-step bandit. We measure
        # BOTH orientations for A and B; this is not a solver-call saving claim.
        advantages = chosen - counts.mean(dim=1)
        advantages = advantages / advantages.std(unbiased=False).clamp_min(1e-8)
    for _ in range(epochs):
        policy = model(states)
        ratio = (policy.log_prob(actions) - old_log_probs).exp()
        gain = torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages)
        loss = -gain.mean() - 0.01 * policy.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()


def run(args):
    if args.out.exists():
        raise ValueError("use a new --out directory")
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    if args.corpus:
        # reuse an already scored corpus so longer training does not repeat solver calls
        pools = json.loads((args.corpus / "layouts.json").read_text())
    else:
        pools = make_pools(args.layout_seed, args.layouts, args.size, args.boxes, args.walls)
    config = {**vars(args), "out": str(args.out), "corpus": str(args.corpus) if args.corpus else None,
              "torch_version": torch.__version__,
              "kind": "orientation-only controlled positive control; validation results"}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.out / "layouts.json").write_text(json.dumps(pools, indent=2) + "\n")
    if args.corpus:
        rows = [json.loads(line) for line in (args.corpus / "puzzles.jsonl").read_text().splitlines()]
    else:
        rows = make_corpus(args, pools)
    if not args.corpus:  # a reused corpus already has its puzzles.jsonl
        with (args.out / "puzzles.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row) + "\n")
    data = {split: tensors(rows, split) for split in ("train", "valid")}
    curves, predictions = [], []
    for seed in args.seeds:
        for setting in ("single", "mirror"):
            torch.manual_seed(seed)
            model = OrientationPolicy(args.size)
            optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
            for update in range(args.updates + 1):
                if update:
                    train_step(model, optimizer, data["train"], setting, args.batch_size, args.epochs)
                if update % 10 == 0 or update == args.updates:
                    for split in data:
                        curves.append({"seed": seed, "setting": setting, "update": update,
                                       "split": split, **evaluate(model, data[split], setting)})
            torch.save({"model": model.state_dict(), "config": config, "seed": seed,
                        "setting": setting}, args.out / f"orientation_{setting}_{seed}.pt")
            with torch.no_grad():
                probabilities = model(data["valid"][0]).probs[:, 1].tolist()
            predictions.append({"seed": seed, "setting": setting, "mirror_probabilities": probabilities})
            print(f"seed {seed}, {setting}: {curves[-1]}", flush=True)
    with (args.out / "curves.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    (args.out / "predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
    summary = {"config": config, "seconds": time.perf_counter() - started,
               "solver_calls": len(rows) * 4,
               "solver_seconds": sum(s["seconds"] for r in rows for s in r["searches"].values()),
               "coverage": {}, "final_validation": [r for r in curves if r["split"] == "valid"
                                                       and r["update"] == args.updates]}
    for split in data:
        subset = [r for r in rows if r["split"] == split]
        summary["coverage"][split] = {"sampled": len(subset), "complete_pairs": len(data[split][0]),
                                       "already_solved": sum(r["already_solved"] for r in subset)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {args.out}; {summary['seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layouts", type=int, default=32)
    parser.add_argument("--replicates", type=int, default=32)
    parser.add_argument("--layout-seed", type=int, default=20261205)
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument("--walls", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--max-expansions", type=int, default=10000)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--corpus", type=Path, default=None,
                        help="reuse layouts.json and puzzles.jsonl from an earlier run")
    args = parser.parse_args()
    if min(args.layouts, args.replicates, args.steps, args.max_expansions,
           args.updates, args.batch_size, args.epochs) < 1:
        parser.error("all counts must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    run(args)
