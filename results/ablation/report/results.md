# Ablation: one knob at a time on the mirror generator

**Default run.** `0.01`: cnn encoder, entropy bonus 0.01, mirror reward, 100 PPO updates.

**What we changed, one knob at a time.**
- *Entropy bonus* (regularization): how much PPO is paid for keeping its move choices random. Too little and the generator can collapse onto a few favorite puzzles.
- *Encoder* (architecture): `mlp` sees the same board flattened into a list, with no convolutions and about as many weights (52,849 vs 53,737 for the cnn).

**What stayed the same.** Reward, training rooms, number of updates, rollout length, optimizer, seeds (0, 1, 2, 3, 4), and the evaluation rooms and random draws.

**What we measured** on 32 rooms that no run trained on, with the same 16 draws per room (512 puzzles per run):
- *Policy entropy*: how random the policy was over the last 10 training updates. This checks the knob did something.
- *Training reward*: mean reward over the last 10 updates.
- *Real puzzles*: distinct boards that still need a push. Higher means more variety. Mirrors count as repeats.
- *Already solved*: draws where the generator handed back a finished board. Lower is better.
- *BFS effort*: expansions breadth first search needs, a stand in for difficulty. Higher means harder. We report it on the real puzzles only, because already solved boards cost nothing and would drag it down, and over all draws to match the earlier study.

## Results at update 100

| Condition | Encoder | Entropy bonus | Policy entropy | Training reward | Real puzzles | Already solved | BFS, real puzzles | BFS, all draws |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | cnn | 0 | 0.49 ± 0.01 | 67.0 ± 12.4 | 177.4 ± 20.1 | 19.3 ± 3.4% | 173.4 ± 19.9 | 141.6 ± 18.8 |
| **0.01** (default) | cnn | 0.01 | 0.54 ± 0.02 | 39.5 ± 8.8 | 183.6 ± 20.2 | 20.2 ± 3.6% | 164.3 ± 19.0 | 131.8 ± 18.4 |
| 0.03 | cnn | 0.03 | 0.52 ± 0.03 | 77.5 ± 14.8 | 220.0 ± 8.6 | 14.2 ± 1.6% | 176.7 ± 16.2 | 152.5 ± 15.8 |
| 0.1 | cnn | 0.1 | 0.68 ± 0.03 | 61.9 ± 8.5 | 257.4 ± 11.5 | 16.3 ± 2.5% | 206.9 ± 7.4 | 173.8 ± 10.7 |
| 0.3 | cnn | 0.3 | 0.81 ± 0.01 | 41.3 ± 3.0 | 330.4 ± 3.5 | 14.6 ± 0.6% | 150.8 ± 7.4 | 128.6 ± 5.6 |
| mlp | mlp | 0.01 | 0.61 ± 0.04 | 66.1 ± 15.0 | 233.6 ± 29.3 | 19.6 ± 3.4% | 170.0 ± 15.2 | 138.1 ± 16.8 |

Cells are means ± standard errors over 5 training seeds. BFS caps at 100: 0 across all runs.

For reference, the default run after update 1 gives 315.6 ± 9.6 real puzzles and 20.4 ± 1.1% already solved.

## Matched changes from the default at update 100

Same seed, same rooms, same draws, so each difference comes from the knob and the training it caused.

| Condition | Real puzzles, by seed | Seeds up | BFS on real puzzles, by seed | Seeds up |
|---|---|---:|---|---:|
| 0 | -109, +40, +85, +16, -63 | 3 of 5 | +10, +100, +3, -9, -59 | 3 of 5 |
| 0.03 | +9, +67, +78, +8, +20 | 5 of 5 | +5, +90, +25, -10, -47 | 3 of 5 |
| 0.1 | +30, +91, +91, +82, +75 | 5 of 5 | +16, +78, +59, +7, +53 | 5 of 5 |
| 0.3 | +95, +192, +196, +117, +134 | 5 of 5 | -43, +58, -25, -35, -22 | 1 of 5 |
| mlp | +52, +45, +12, +91, +50 | 5 of 5 | -43, +64, -31, -3, +42 | 2 of 5 |

## Reproduction

From the repository root, with PyTorch and Matplotlib installed, choose a new results directory and run:

```sh
for seed in 0 1 2 3 4; do
  for weight in 0 0.01 0.03 0.1 0.3; do
    python train.py --setting mirror --seed "$seed" --entropy-coef "$weight" --layouts 32 --updates 100 --out "results/ablation-repeat/$weight-seed$seed"
  done
  python train.py --setting mirror --seed "$seed" --arch mlp --layouts 32 --updates 100 --out "results/ablation-repeat/mlp-seed$seed"
  python evaluate_ablation.py results/ablation-repeat --seed "$seed" --conditions 0 0.01 0.03 0.1 0.3 mlp
done
python summarize_ablation.py results/ablation-repeat results/ablation-repeat/report
```

Runs trained on different machines do not give identical puzzles, so train every condition on one machine.
