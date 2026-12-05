***Reward overfitting in Sokoban***

We want to study whether an RL model learns what we actually want, or just learns what gets a high score. In this project, the model makes Sokoban puzzles and a solver scores them. The question is whether the model makes puzzles that are truly HARDER to solve across different solvers, or mostly learns to simply overfit to and slow down the solver used for training!

Our main question is whether averaging rewards across a puzzle and its mirror helps a generator make puzzles whose search difficulty carries over to other solvers. By difficulty, we mean positions explored while searching for a solution, not difficulty for a human player.

We use PPO to train a small CNN with a policy head and a value head. The CNN sees the walls, goals, boxes, and player position. The policy head chooses a move and the value head estimates the reward it expects to get. Generation starts with the puzzle solved, then uses legal walks and pulls to move backward. Keeping those moves gives us a solution for every puzzle.

We train two separate copies of the same CNN with PPO. A gets the number of positions A* expands on the original puzzle as its reward. B gets (original count + mirror count) / 2, using the same A* settings for both. So if the original takes 100 expansions and the mirror takes 40, A gets 100 and B gets 70. If a required solve hits the search limit, that puzzle gets zero reward.

***The mirror flips the whole board left to right, including the walls, goals, boxes, and player.*** It keeps equivalent solutions and the same shortest solution length, but A* can do more searching in one orientation because of its search order. Averaging makes the reward the same for either orientation. What we do not know is whether training on that reward makes puzzles harder for other solvers too.

*Symmetry and data augmentation are existing ideas in RL. Our specific application is to average a solver's scores across equivalent puzzle orientations and test whether that improves transfer. We are changing the reward, rather than adding mirrored observations to the CNN's training data.*

![How A and B generate puzzles, how each puzzle is mirrored, and which scores PPO uses](figures/reward-flow.png)

Read the diagram from top to bottom. A and B start from the same solved board and make their own puzzles. Each panel then shows that model's puzzle beside its actual mirror. A uses only the original A* count for its reward. B averages both counts. These are real examples sampled from saved models on a training layout to explain the reward rule, not evidence that either model is better.

We will compare checkpoints on new layouts using a different A* search order, FIFO A*, BFS, and a random puzzle generator as the baseline. We will measure search effort, shortest solution length, repeated puzzles, and how often solvers hit their limits. B needs two scoring calls per puzzle, so we also account for the extra compute.

The result we are looking for is a gap between training scores and performance with other graders. If A's training score rises without a similar improvement elsewhere, that would suggest it learned something specific to its grader. If B's puzzles take more work across other graders while staying varied, that would support averaging as a way to reduce that dependence. We might also find little difference between A and B. The early experiment below does not show a consistent benefit from averaging.

Data

We generate our own boards, starting with 7x7 rooms and two boxes. We keep separate wall layouts for training, validation, and testing, with rotated and mirrored copies in the same split. PPO learns from the moves it takes and the scores those puzzles get. It does not need a fixed dataset of ideal puzzles to copy.

DeepMind also provides Boxoban, a public dataset of 10x10 puzzles with four boxes. That could be useful for a later experiment, but our current code does not use it. We are starting smaller so we can afford repeated solver calls during training. Dataset: https://github.com/google-deepmind/boxoban-levels

Related work

Symmetry gives us another reason to try this. Lin et al., Invariant Transform Experience Replay (2020), use reflection symmetries to create extra valid training trajectories in robotics. Their results show that symmetry can help RL learn more efficiently. They augment trajectories, while we average the final puzzle's solver scores. Paper: https://arxiv.org/abs/1909.10707

Raileanu et al., Automatic Data Augmentation for Generalization in Reinforcement Learning (NeurIPS 2021), introduce DrAC, which encourages the policy and value function to stay consistent under suitable input transformations. They evaluate it with PPO and show improved generalization. Our change is simpler and different: we average the reward rather than adding consistency losses. Symmetry and augmentation are established ideas in RL, but these papers do not show that mirror averaged Sokoban rewards improve transfer across solvers. That is what we want to test. Paper: https://proceedings.neurips.cc/paper_files/paper/2021/file/2b38c2df6a49b97f706ec9148ce48d86-Paper.pdf

Coste et al., Reward Model Ensembles Help Mitigate Overoptimization (ICLR 2024), find that conservative scoring across several reward models reduces overoptimization in their PPO experiments. That gives us a reason to test more than one score, although our mirror average is a different method. Paper: https://arxiv.org/abs/2310.02743

Eisenstein et al., Helping or Herding? (COLM 2024), show that reward ensembles can help but still fail when the models share the same mistakes. This matters here because a puzzle and its mirror still use the same solver. Averaging does not automatically remove its weaknesses. Paper: https://arxiv.org/abs/2312.09244

Liu et al., RRM (ICLR 2025), study reward models that confuse quality with details like response length and formatting. They use data augmentation to reduce those effects. Our related question is whether board orientation changes the reward without changing the shortest solution. These papers study learned language model rewards, so their results do not establish that our solver setup will behave the same way. Paper: https://arxiv.org/abs/2409.13156

For Sokoban, Khalifa et al.'s PCGRL (2020) already uses PPO to learn level generation. More recently, Siper et al. (2026) use language models to evolve Python generators for Sokoban and other games. Our focus is the comparison between scoring rules and whether their difficulty carries over to other graders. Papers: https://arxiv.org/abs/2001.09212 and https://arxiv.org/abs/2608.17947

### Running the PPO generator

The generator uses PyTorch. In a Python 3.12 environment, run `python -m pip install torch` and then `python -m unittest -v`. For a small CPU run of each reward setting:

```sh
python train.py --setting single --updates 2 --out results/smoke-single
python train.py --setting mirror --updates 2 --out results/smoke-mirror
```

Both commands use the same initial weights and training layout sequence for the same seed. The CNN samples legal reverse moves for up to 60 steps and receives the terminal reward from `reward.py`. PPO uses an undiscounted return and a learned value baseline. Each run writes its config, layout splits, per-update scores and solver costs, and model weights at update 1, every tenth update, and the final update. Use a fresh output directory for each run.

For GPU runs, pass `--device cuda`. Keep `--layout-seed` fixed across runs and vary `--seed` for independent training replicates. The logged scores come from the training layouts. Compare checkpoints on held-out layouts before drawing conclusions about transfer. Equal numbers of puzzles give the mirror setting twice as many solver calls.

The current three seed validation results are in [results-plain.txt](results-plain.txt). Each finding includes the numbers behind it. The matching raw scores, training logs, layout splits, and all saved checkpoints are in [results/paired](results/paired). These are separate from the earlier test results below.

The larger board experiment trains fresh A and B models on 8x8 boards with three boxes and six inner walls. Both keep the same 60 move generation budget, 100 updates, 32 episodes per update, and three training seeds. The CNN uses the same layer design, with a larger input and flattened layer for the larger board. Results and checkpoints go in results/larger_paired. This compares two board settings, not board size alone, since the box and wall counts also change.

To repeat the full larger board experiment in a new folder:

```sh
python run_larger_boards.py --out results/larger_repeat
```

This trains both rewards, evaluates the saved models with all five solver configurations, checks orientation at updates 1 and 100, and compares puzzles at matching solution lengths. It also evaluates B at update 50 to match A's training solver call count. Capped searches stay marked separately. The length comparison only uses shared positive lengths and puzzles completed by all three evaluation solvers.

### Earlier test experiment

We trained each reward setting for 100 updates on the same 32 layouts, then evaluated each seed on 32 unseen layouts. Across three seeds and 16 samples per test layout, single-reward puzzles averaged 36.1 alternate A* expansions and 137.4 BFS expansions. Mirror-reward puzzles averaged 29.3 and 104.9, respectively. Mirror scored higher for one of the three seeds. All puzzles were solved within the search limit.

For new experiments, install NumPy alongside PyTorch and run from the repo root. To generate the diagram, install Pillow 10.1 or later. The commands below use validation layouts and a fresh results/reproduction folder so they do not overwrite the saved runs. The numbers above came from the earlier test run, not these new validation outputs.

FIFO A* is an extra EVAL. When search priorities tie, it checks the position added first instead of preferring the one closer to a goal. This changes the solver's search behavior without changing the training reward. It is still A*, not a new solver family.

The orientation check now compares both A and B at updates 1 and 100, using the move budget and search limit saved with each model. Update 1 already includes one training update. It reports the original versus mirror difference, its absolute size, and its size relative to the average search count. We need the absolute gap because positive and negative differences can cancel out.

Evaluation defaults to validation layouts. Use --split test explicitly for a final test run; the earlier test split has already been inspected. Each CSV keeps searches that hit their limit marked separately. Summary medians use completed solves only, and comparisons with incomplete searches are withheld. The bootstrap intervals vary layouts while holding the three training seeds fixed.

```sh
for seed in 0 1 2; do
  for setting in single mirror; do
    python train.py --setting "$setting" --seed "$seed" --updates 100 --layouts 32 --out "results/reproduction/$setting-$seed"
  done
  python evaluate_transfer.py results/reproduction --seed "$seed"
  python check_orientation.py results/reproduction --seed "$seed"
done
python summarize_transfer.py results/reproduction
python plot_transfer.py results/reproduction figures/reward-flow.png
```

The diagram also saves figures/reward-flow.json with the exact boards, scores and example selection rule. It uses the first distinct pair needing at least two solution moves with an orientation difference. It is an illustration of the method, not a representative sample of all results.


Learning curves

Install Matplotlib for the plots with `python -m pip install matplotlib`.

learning_curves.py loads updates 1, 10, 20, through 100 from the saved models. Each checkpoint makes 16 puzzles from each of the same 32 validation layouts. We reuse the random draws across checkpoints and rewards, but the models can still make different puzzles. This checks how learning changes the outputs without changing the evaluation setup.

The plots keep training reward and validation reward separate. Training reward is averaged over the previous ten updates, or just update 1 for the first point. Validation reward uses each method's actual rule, including zero when required scoring does not finish. Each EVAL panel shows completed search counts only. The last panel shows the fraction of puzzles with at least one unfinished EVAL search. The detailed raw score plots show the three seeds as thin lines and their mean as a bold line. They are not confidence intervals.

```sh
python learning_curves.py results/paired --out results/curves_7x7
python learning_curves.py results/larger_paired --out results/curves_8x8
python plot_learning_curves.py results/curves_7x7
python plot_learning_curves.py results/curves_8x8
```

Use a fresh output folder when repeating an evaluation. Each folder contains raw scores, a summary, and PNG and PDF plots. These use validation layouts, not the final test set. Update 1 already includes one PPO update, so it is not an untrained baseline.

The main learning-curves plot now puts reward and each EVAL on the same axes. A is the top row and B is the bottom row. Blue is training reward and dashed orange is EVAL. Each curve divides its three seed mean by its own update 1 mean, so 2 means twice its starting score. Compare the trends, not absolute counts or the size of the gap between lines. Update 1 is a noisy, already trained reference point.

validation-transfer shows the reward rule and each EVAL on the same validation puzzles, using the same relative scaling. This separates changes across layouts from changes across solvers. learning-details keeps the original raw scores, individual seed lines and search limit panel. Every figure is saved as PNG and PDF. No training or scores changed for this plotting update.

Investigating the drops

investigate_drops.py checks solution length, unique puzzle counts and already solved outputs across the saved checkpoints. It also compares BFS scores after removing trivial boards, removing repeats, and matching solution lengths between checkpoints. It uses the previously identified drop windows, not a fresh test set.

Run `python investigate_drops.py --out results/drop_repeat` in a new output folder. The current plots, per seed numbers and short reflection are in results/drop_analysis. This is the separate part 2 follow-up to the learning curves.

### Ablations: entropy bonus and encoder

We changed one knob at a time on the 7×7 mirror generator and kept everything else the same, including the seeds, the 32 new evaluation rooms and the random draws. Each condition has five training seeds. The default is the cnn with an entropy bonus of 0.01. The [results](results/ablation/report/results.md) explain each measure and include the commands to rerun everything.

![Ablation results](results/ablation/report/ablation.png)

- **Training narrows the generator.** After one update the default makes about 316 real puzzles per 512 draws. After 100 updates it makes about 184. A real puzzle is a distinct board that still needs a push.
- **A bigger entropy bonus keeps more variety.** Real puzzles rise steadily with the bonus: 177, 184, 220, 257 and 330 for 0, 0.01, 0.03, 0.1 and 0.3. Against the default, 0.03, 0.1 and 0.3 all increased variety in five of five seeds. Panel A shows the bonus really does keep the policy more random while it trains.
- **0.1 looks like the sweet spot.** It is the only setting that gave both more variety and harder puzzles in all five seeds. BFS effort on real puzzles rose from 164 to 207. At 0.3 the policy barely moves from where it started, so variety returns to the untrained level, but the puzzles get easier in four of five seeds.
- **0 and 0.01 look the same.** Each wins in about half the seeds, so the default bonus is too small to matter.
- **The cnn matters for difficulty, not variety.** An mlp with about as many weights but no convolutions keeps more variety in five of five seeds, but its puzzles are not harder (two of five seeds). Its policy also stays more random (0.61 vs 0.54), so we read this as the mlp learning less from the reward, not as a better generator.

All 30 runs were trained on one Linux CPU, about 40 seconds each. Runs trained on different machines do not produce the same puzzles, so these numbers replace the earlier three-seed entropy study instead of adding to it. To rebuild the table and figure from the checked-in evaluation data, run:

```sh
python summarize_ablation.py results/ablation results/ablation/report
```
