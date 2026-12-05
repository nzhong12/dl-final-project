"""compare checkpoints on the same held-out boards for one training seed."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import torch

from board import (OPPOSITE, REVERSE_ACTIONS, encode, layout_key, legal_reverse_actions,
                   mirror, parse_board, puzzle_key, render, replay, reverse_move)
from solve import solve
from train import Generator


@torch.inference_mode()
def generate(model, start, noise):
    # reuse the same random draws for every policy, even if a rollout stops early
    boards = [start] * noise.shape[1]
    histories = [[] for _ in boards]
    for draws in noise:
        legal = [legal_reverse_actions(b) for b in boards]
        active = [i for i, actions in enumerate(legal) if actions]
        if not active:
            break
        mask = torch.tensor([[a in legal[i] for a in REVERSE_ACTIONS] for i in active])
        if model is None:
            logits = torch.zeros_like(mask, dtype=torch.float).masked_fill(~mask, -torch.inf)
        else:
            policy, _ = model(torch.tensor([encode(boards[i]) for i in active]), mask)
            logits = policy.logits
        chosen = (logits + draws[active]).argmax(dim=1)
        for i, action_idx in zip(active, chosen.tolist()):
            action = REVERSE_ACTIONS[action_idx]
            histories[i].append(OPPOSITE[action[-1]])
            boards[i] = reverse_move(boards[i], action)
    for board, moves in zip(boards, histories):
        assert replay(board, reversed(moves)) == start
    return boards


@lru_cache(maxsize=8192)
def score(board, cap):
    results = {
        "train_astar": solve(board, order="LURD", max_expansions=cap),
        "mirror_astar": solve(mirror(board), order="LURD", max_expansions=cap),
        "alternate_astar": solve(board, order="RDLU", max_expansions=cap),
        "bfs": solve(board, method="bfs", order="URDL", max_expansions=cap),
        "fifo_astar": solve(board, order="LURD", tie_break="fifo", max_expansions=cap),
    }
    lengths = {len(r.solution) for r in results.values() if r.status == "solved"}
    assert len(lengths) <= 1
    return {"shortest_moves": next(iter(lengths), None),
            **{k: v.expanded for k, v in results.items()},
            **{k + "_status": v.status for k, v in results.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    torch.set_num_threads(1)
    models = {"random": None}
    reference = None
    for setting, update in [("single", 100), ("mirror", 50), ("mirror", 100)]:
        run = args.root / f"{setting}-{args.seed}"
        pools = json.loads((run / "layouts.json").read_text())
        ckpt = torch.load(run / f"generator_{update:04d}.pt", map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if cfg.get("grader", "astar") != "astar":
            raise ValueError("Use run_greedy.py for greedy-trained checkpoint evaluation")
        assert (cfg["setting"], cfg["seed"], ckpt["update"]) == (setting, args.seed, update)
        design = (pools, cfg["steps"], cfg["max_expansions"], cfg["size"])
        if reference is None:
            reference = design
        assert design == reference
        model = Generator(cfg["size"])
        model.load_state_dict(ckpt["model"])
        models[f"{setting}_{update}"] = model.eval()

    walls = [{layout_key(parse_board(item["board"])) for item in pools[split]}
             for split in ("train", "valid", "test")]
    assert not (walls[0] & walls[1] or walls[0] & walls[2] or walls[1] & walls[2])
    prefix = "validation" if args.split == "valid" else "heldout"
    path = args.root / f"{prefix}-{args.seed}.csv"
    if path.exists():
        parser.error(f"output already exists: {path}")
    writer = None
    with path.with_suffix(".tmp").open("x", newline="") as out:
        for item in pools[args.split]:
            start = parse_board(item["board"])
            noise_seed = 10000000000 * (1 + args.seed) + item["seed"]
            rng = torch.Generator().manual_seed(noise_seed)
            # adding gumbel noise to the logits samples an action from the policy
            noise = -torch.empty(cfg["steps"], args.replicates, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
            for condition, model in models.items():
                for rep, board in enumerate(generate(model, start, noise)):
                    row = {"seed": args.seed, "layout": item["layout_id"], "rep": rep,
                           "noise_seed": noise_seed, "condition": condition, "board": render(board),
                           "puzzle_key": puzzle_key(board), **score(board, cfg["max_expansions"])}
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    path.with_suffix(".tmp").replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    main()
