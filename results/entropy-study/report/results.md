# Does a stronger PPO entropy bonus preserve puzzle diversity?

The primary outcome is distinct puzzles per 512 samples at update 100. Horizontal mirrors count as duplicates. The secondary outcomes are already-solved starts, BFS search effort, and change in diversity from updates 80 to 100.

| Entropy bonus | Unique at 80 | Unique at 100 | Already solved at 100 | Mean BFS at 100 | BFS caps at 100 |
|---|---:|---:|---:|---:|---:|
| 0 | 200.0 | 206.3 | 17.9% | 137.5 | 0 |
| 0.01 | 205.7 | 202.0 | 19.3% | 132.9 | 0 |
| 0.03 | 224.7 | 219.0 | 24.2% | 104.7 | 0 |

Cells are seed means except for caps, which are summed. BFS includes solved starts and repeats, and counts capped searches at their 10,000-expansion limit.

## Matched changes from the default at update 100

- 0 minus 0.01, unique, by seed (0, 1, 2): +10.0, -38.0, +41.0.
- 0 minus 0.01, bfs_mean, by seed (0, 1, 2): +18.1, -19.4, +14.9.
- 0.03 minus 0.01, unique, by seed (0, 1, 2): -44.0, -10.0, +105.0.
- 0.03 minus 0.01, bfs_mean, by seed (0, 1, 2): -86.7, -9.3, +11.4.

## Reproduction

All nine models were trained from scratch on the CPU with identical initialization within each seed, the original 32 training rooms, 100 updates, 32 episodes per update, 60 reverse moves, and the mirror reward. Each checkpoint was frozen and evaluated on the same 32 new room geometries and the same 16 draws per room. These rooms exclude every geometry in the original 7×7 train, validation, and test splits. Room sampler seed 65537. The number of independent training replicas is three per coefficient.

From the repository root, with PyTorch and Matplotlib installed, choose a new results directory and run:

```sh
for seed in 0 1 2; do
  for weight in 0 0.01 0.03; do
    python train.py --setting mirror --seed "$seed" --entropy-coef "$weight" --layouts 32 --updates 100 --out "results/entropy-repeat/${weight}-seed${seed}"
  done
  python evaluate_entropy.py results/entropy-repeat --seed "$seed"
done
python summarize_entropy.py results/entropy-repeat results/entropy-repeat/report
```
