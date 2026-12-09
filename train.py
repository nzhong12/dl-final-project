"""train a sokoban generator with a reward at the end of each rollout."""
import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from board import REVERSE_ACTIONS, encode, legal_reverse_actions, parse_board, reverse_move
from pilot import make_pools
from reward import grade


class Generator(nn.Module):
    def __init__(self, size, arch="cnn"):
        super().__init__()
        if arch == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv2d(4, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                nn.Flatten(), nn.Linear(16 * size * size, 64), nn.ReLU(),
            )
        elif arch == "mlp":
            # no convolutions, about as many weights as the cnn on 7x7 boards
            self.encoder = nn.Sequential(
                nn.Flatten(), nn.Linear(4 * size * size, 200), nn.ReLU(),
                nn.Linear(200, 64), nn.ReLU(),
            )
        else:
            raise ValueError("arch must be cnn or mlp")
        self.policy = nn.Linear(64, len(REVERSE_ACTIONS))
        self.value = nn.Linear(64, 1)

    def forward(self, states, masks):
        features = self.encoder(states)
        logits = self.policy(features).masked_fill(~masks, -torch.inf)
        return Categorical(logits=logits), self.value(features).squeeze(-1)


@dataclass
class Batch:
    states: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor


@torch.no_grad()
def collect(model, starts, steps, setting, max_expansions, method="astar"):
    """keep episode ids so early stops still get the right reward."""
    device = next(model.parameters()).device
    boards = list(starts)
    history = []
    active = list(range(len(boards)))
    for _ in range(steps):
        indices, masks = [], []
        for i in active:
            legal = legal_reverse_actions(boards[i])
            if legal:
                indices.append(i)
                masks.append([action in legal for action in REVERSE_ACTIONS])
        if not indices:
            break
        states = torch.tensor([encode(boards[i]) for i in indices], device=device)
        masks = torch.tensor(masks, device=device)
        policy, values = model(states, masks)
        actions = policy.sample()
        history.append((states, masks, actions, policy.log_prob(actions), values, indices))
        for i, action in zip(indices, actions.tolist()):
            boards[i] = reverse_move(boards[i], REVERSE_ACTIONS[action])
        active = indices

    grades = [grade(board, setting=setting, max_expansions=max_expansions, method=method) for board in boards]
    if not history:
        return None, grades
    states, masks, actions, log_probs, values, episode_ids = zip(*history)
    # with no discount, each move gets the final score for its puzzle
    returns = torch.tensor([grades[i].reward for ids in episode_ids for i in ids], device=device)
    batch = Batch(torch.cat(states), torch.cat(masks), torch.cat(actions),
                  torch.cat(log_probs), torch.cat(values), returns)
    return batch, grades


def update(model, optimizer, batch, epochs, minibatch, entropy_coef=0.01):
    advantages = batch.returns - batch.values
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    for _ in range(epochs):
        order = torch.randperm(len(advantages), device=advantages.device)
        for ids in order.split(minibatch):
            policy, values = model(batch.states[ids], batch.masks[ids])
            ratio = (policy.log_prob(batch.actions[ids]) - batch.log_probs[ids]).exp()
            gain = ratio * advantages[ids]
            clipped = ratio.clamp(0.8, 1.2) * advantages[ids]
            policy_loss = -torch.minimum(gain, clipped).mean()
            value_loss = nn.functional.smooth_l1_loss(values, batch.returns[ids])
            loss = policy_loss + 0.5 * value_loss - entropy_coef * policy.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=["single", "mirror"], required=True)
    parser.add_argument("--grader", choices=["astar", "greedy"], default="astar")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this run")
    parser.add_argument("--updates", type=int, default=50)
    parser.add_argument("--episodes", type=int, default=32, help="puzzles per PPO update")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="weight on the policy entropy bonus")
    parser.add_argument("--arch", choices=["cnn", "mlp"], default="cnn", help="encoder before the policy and value heads")
    parser.add_argument("--seed", type=int, default=0, help="policy and rollout seed")
    parser.add_argument("--layout-seed", type=int, default=7, help="matches pilot.py --seed")
    parser.add_argument("--layouts", type=int, default=8, help="layouts per split, as in pilot.py")
    parser.add_argument("--train-layouts", type=int, default=None,
                        help="train on only the first N training layouts (N <= --layouts)")
    parser.add_argument("--size", type=int, default=7)
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument("--walls", type=int, default=4)
    parser.add_argument("--max-expansions", type=int, default=10000)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if min(args.updates, args.episodes, args.steps, args.epochs, args.minibatch,
           args.layouts, args.max_expansions) < 1:
        parser.error("training counts and expansion budget must be positive")
    if args.train_layouts is not None and not 1 <= args.train_layouts <= args.layouts:
        parser.error("--train-layouts must be between 1 and --layouts")
    if not math.isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("--entropy-coef must be finite and nonnegative")
    if args.out.exists():
        parser.error("--out must be a new directory")

    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(1)
    rng = random.Random(args.seed)
    pools = make_pools(args.layout_seed, args.layouts, args.size, args.boxes, args.walls)
    if args.train_layouts:
        # keep the validation and test rooms fixed while varying how many training rooms are used
        pools["train"] = pools["train"][:args.train_layouts]
    train_boards = [parse_board(item["board"]) for item in pools["train"]]
    model = Generator(args.size, args.arch).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    args.out.mkdir(parents=True)
    config = {**vars(args), "out": str(args.out)}
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.out / "layouts.json").write_text(json.dumps(pools, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "config": config, "update": 0},
               args.out / "generator_0000.pt")
    with (args.out / "metrics.jsonl").open("w") as log:
        for step in range(1, args.updates + 1):
            starts = rng.choices(train_boards, k=args.episodes)
            batch, grades = collect(model, starts, args.steps, args.setting, args.max_expansions,
                                    method=args.grader)
            entropy = None
            if batch is not None:
                with torch.no_grad():  # how random the policy was on the moves it just made
                    entropy = model(batch.states, batch.masks)[0].entropy().mean().item()
                update(model, optimizer, batch, args.epochs, args.minibatch, args.entropy_coef)
            searches = [s for g in grades for s in g.searches]
            metrics = {"update": step, "puzzles": len(grades),
                       "moves": len(batch.actions) if batch is not None else 0,
                       "mean_reward": sum(g.reward for g in grades) / len(grades), "entropy": entropy,
                       "usable_puzzles": sum(g.usable for g in grades),
                       "solver_calls": len(searches), "expanded": sum(s.expanded for s in searches),
                       "solver_seconds": sum(s.seconds for s in searches)}
            line = json.dumps(metrics)
            print(line, flush=True)
            print(line, file=log, flush=True)
            if step == 1 or step % 10 == 0 or step == args.updates:
                torch.save({"model": model.state_dict(), "config": config, "update": step},
                           args.out / f"generator_{step:04d}.pt")


if __name__ == "__main__":
    main()
