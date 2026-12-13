***Reward overfitting in Sokoban***

Qualitative puzzle pictures are available as [a four-board overview](figures/puzzle_examples/overview.png),
[random versus trained](figures/puzzle_examples/random_vs_trained.png), and
[entropy 0.01 versus 0.1](figures/puzzle_examples/entropy_comparison.png), with PDF copies in the same folder.
These are real saved evaluation boards, matched by room and sampling draw within
each comparison. Source rows, selection rules and verified scores are recorded
in [examples.json](figures/puzzle_examples/examples.json). The pictures illustrate
how outputs differ; use the aggregate results to compare performance or diversity.
Run `python puzzle_pictures.py` to reproduce them. The reward-flow diagram can be
redrawn from its unchanged examples with
`python plot_transfer.py results/paired figures/reward-flow.png --saved-example`.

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

### Controlled mirror stress test

The original solver barely reacts to mirrors. We added a separate experiment
where A* prefers player positions farther left when two states have the same
f = g + h priority. The default solver is unchanged. This optional tie rule still
finds shortest solutions; it just makes presentation matter more to search effort.

We freeze a collection of randomly reverse-generated puzzles and train a small
CNN to choose whether to emit each puzzle as-is or mirrored. This isolates the
orientation decision. It does **not** retrain the full reverse-move generator.
The network follows the existing two-convolution encoder style, with a two-action
head. One-step PPO uses the exact pair mean as its baseline instead of a value
head. Both A and B start at a 50/50 choice and use the same corpus and updates.

A receives the chosen orientation's count. B receives the pair average, so there
is no reward advantage to flipping. B stays at 50/50 in this implementation.
That is a mathematical control, not evidence that B generates better puzzles.
Both counts are cached for both conditions; there is no solver-call saving claim.

We ran three seeds for each condition, for 150 updates. These are gains over a
random orientation on the same completed validation pairs:

| Run | Validation pairs | Oracle gain, stress grader | A learned gain, stress grader | A gain, original grader |
| --- | ---: | ---: | ---: | ---: |
| First run: 32 layouts per split | 1,024 | 6.04% | 0.01% | 0.08% |
| Broader run: 128 layouts per split | 4,096 | 6.15% | 1.80% | 0.05% |

All scored searches finished. Trivial puzzles stay included. The broader run's
three learned gains are 1.84%, 1.80%, and 1.77%. Its original-solver oracle gain
is only 0.87%. A's training gain is about 2.91% in both runs; B's gain is zero.
The broader run was exploratory, prompted by the first run's failure to transfer.
It changes both corpus seed and layout count, so this is not a clean ablation of
layout count. Both runs and all seeds are retained; final test layouts are unused.

The result is modest but useful: the CNN can learn a scoring shortcut in the
constructed setting. Most of its gain disappears with the original grader.
The first run also shows that learning the shortcut on training puzzles does not
guarantee transfer to new layouts. None of this proves improved puzzle quality
or changes the original full-generator results.

![Available mirror shortcut](figures/mirror_stress_broad/01_available_shortcut.png)
![Training and validation gains](figures/mirror_stress_broad/02_learned_shortcut.png)
![The same puzzle in two orientations](figures/mirror_stress_broad/03_same_puzzle.png)

The example shows the largest validation gap, not a typical puzzle. All figures
also have PDF copies. Plain-language findings and per-seed numbers are in
[figures/mirror_stress_broad/findings.txt](figures/mirror_stress_broad/findings.txt).
The [first run's figures](figures/mirror_stress) remain available for comparison.
Configs, exact boards, all solver results, curves, predictions and weights live
in `results/mirror_stress` and `results/mirror_stress_broad`.

To reproduce with Python 3.12 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python mirror_stress.py --out results/mirror_repeat
python plot_mirror_stress.py results/mirror_repeat --out figures/mirror_repeat
python mirror_stress.py --out results/mirror_broad_repeat --layouts 128 --replicates 32 --layout-seed 20261206
python plot_mirror_stress.py results/mirror_broad_repeat --out figures/mirror_broad_repeat
```

Use new output folders. Scores in the plots are exact expectations under each
policy's action probabilities, so they do not add evaluation sampling noise.
Thin lines show individual seeds, not confidence intervals. Search-capped pairs
would be excluded jointly and reported in coverage; they never become exact
effort scores. Layout splits group rotated and mirrored wall patterns together.

### Full generator trained against greedy search

This is the direct A-versus-B experiment with a more mirror-sensitive grader.
We trained the existing CNN + PPO reverse-move generator from scratch on 7x7
boards, using greedy best-first search for rewards. Greedy prioritizes the
box-to-goal distance estimate, uses insertion order for equal estimates, and
keeps the first discovered route to each state. It does not use the earlier
left-preferring tie rule or an orientation-choice network. A* remains the default.

Both runs use seed 0, identical starting weights and train/validation layouts,
100 updates, 32 episodes per update, and 60 reverse moves. A receives the emitted
puzzle's greedy count; B receives the average of the puzzle and its mirror.
An unfinished required solve gets zero reward. Greedy's returned solutions are
legal but need not be shortest, so A* and BFS supply the optimal-length metric.

Before training, 512 random validation puzzles showed an oracle orientation gain
of **4.67% for greedy versus 1.62% for A***. This is the gain from evaluating both
orientations and choosing the higher count, relative to a fair random choice.
The average per-puzzle relative mirror gap was 10.71% for greedy on nontrivial
pairs; that is a different statistic. We did not reproduce or assume a previously
reported 6% value.

Final results on 512 validation samples per model:

| Metric | Random | A, update 100 | B, update 100 | B, update 50 |
| --- | ---: | ---: | ---: | ---: |
| Mean of both greedy orientations | 11.09 | 29.41 | 20.49 | 18.06 |
| Different-order greedy | 10.47 | 26.97 | 19.27 | 18.27 |
| Original A* | 22.57 | 64.00 | 45.02 | 46.48 |
| BFS | 72.93 | 202.09 | 165.16 | 154.47 |
| Shortest solution, moves | 5.00 | 6.93 | 6.92 | 6.78 |
| Unique puzzles, counting mirrors once | 411 | 293 | 252 | 299 |
| Already solved | 15.4% | 12.9% | 7.2% | 8.0% |
| Training reward calls | — | 3,200 | 6,400 | 3,200 |

All searches completed. A100/B100 match episode counts; A100/B50 match scoring
calls but have different training update counts. Actual training times and solver
costs are saved too. We evaluated every planned checkpoint, including update 0;
we did not choose the final checkpoint based on which method won.

In this pilot, B did not improve transfer effort, though it produced fewer
already-solved boards. A's final emitted greedy count was 32.05 versus a mirror
average of 29.41, a 2.64-state orientation bonus. Almost all that bonus comes from
one validation layout (its contribution is 2.68 states, offset elsewhere).
The largest observed pair was **938 versus 29 expansions**, with the same
15-move optimal solution length. That example establishes a real orientation
effect, but it is an extreme example and does not establish broad exploitation.
One seed is insufficient for a general claim that either reward is better.

![Full generator learning and transfer](figures/greedy_7x7/02_learning_and_transfer.png)
![A real greedy mirror gap](figures/greedy_7x7/04_real_mirror_example.png)

Five PNG/PDF figures cover the baseline mirror effect, learning and transfer,
puzzle quality, an actual board pair, and the orientation bonus. See
[the plain findings](figures/greedy_7x7/findings.txt) and
[raw results and checkpoints](results/greedy_7x7). Final test layouts are unused.

```sh
python run_greedy.py --out results/greedy_repeat
python plot_greedy.py results/greedy_repeat --out figures/greedy_repeat
```

For a standalone training run, add `--grader greedy` to `train.py`. Use the greedy
experiment evaluator rather than the older A*-specific evaluation scripts, which
now reject a greedy training config instead of silently labeling its reward A*.

### Greedy follow-up: three training seeds

We repeated the same full-generator experiment with seeds 1 and 2. The layout
seed, architecture, training budget, reward rules and final update remained
fixed. This gives six models and 19,200 training episodes across seeds 0, 1 and 2.

| Final validation metric, mean across seeds | A | B |
| --- | ---: | ---: |
| Greedy effort averaged across both orientations | 24.40 | 20.96 |
| Different-order greedy | 23.15 | 20.02 |
| Original A* | 52.55 | 44.61 |
| BFS | 176.17 | 157.40 |
| Shortest solution, moves | 6.88 | 6.96 |
| Unique puzzles per 512 samples | 281.67 | 265.33 |
| Already solved | 8.8% | 6.1% |

B scores higher on the four effort metrics in one of three seeds; A scores
higher in the other two. At matched reward calls (A100 versus B50), mean BFS
effort is 176.17 versus 147.19. All final greedy pairs, A* searches and BFS
searches complete. The results do not show a consistent transfer advantage for
mirror averaging, though B produces fewer trivial outputs. Similar mean solution
lengths are useful context, but are not the same as a length-matched analysis.

This strengthens the original pilot without turning it into proof. Three seeds
share the same wall-layout splits. The curves show run-to-run variation, not
confidence intervals. We have not evaluated the reserved test layouts.

![Greedy experiment across three seeds](figures/greedy_three_seeds/learning_curves.png)

[Combined findings](figures/greedy_three_seeds/findings.txt),
[per-seed final scores](figures/greedy_three_seeds/final_scores.csv),
[seed 1 results](results/greedy_7x7_seed1), and
[seed 2 results](results/greedy_7x7_seed2) are saved with the original seed 0 run.

```sh
python run_greedy.py --out results/greedy_seed1_repeat --seed 1
python run_greedy.py --out results/greedy_seed2_repeat --seed 2
python summarize_greedy_seeds.py results/greedy_7x7 results/greedy_7x7_seed1 results/greedy_7x7_seed2 --out figures/greedy_three_seeds
```

The experimental material is ready to use in the presentation. Final slides
and the PDF report/reflection remain to be finished before treating the whole
project as submission-ready.

### Final test results

We ran the frozen evaluation once on the test layouts. It uses the same scripts, checkpoints and settings as validation: A and B at update 100, B at update 50 (the same number of solver calls as A), and a random generator, with 16 samples on each of 32 layouts and three seeds. Intervals are 95% bootstrap intervals over layouts with the seeds held fixed. The 8×8 test layouts had never been used. The 7×7 test layouts were looked at once before, in the earlier test experiment with older models, so the 8×8 result is the cleaner check.

| 7×7 test, mean expansions | Random | A, update 100 | B, update 100 | B, update 50 |
| --- | ---: | ---: | ---: | ---: |
| Alternate A* | 26.7 | 35.9 | 37.7 | 31.6 |
| FIFO A* | 37.1 | 50.7 | 50.3 | 43.5 |
| BFS | 97.1 | 143.1 | 123.6 | 114.8 |

- **A learns something that transfers.** On unseen 7×7 layouts, A's puzzles need more search than random ones for every evaluation solver and in all three seeds: +9.2 alternate A* expansions [+1.8, +16.8], +46.0 BFS [+14.6, +79.5] and +13.6 FIFO A* [+3.1, +24.2]. The gains are about half their validation size.
- **B does not beat A.** B minus A is +1.9 alternate A* [−12.8, +20.7], −19.5 BFS [−67.4, +36.4] and −0.3 FIFO A* [−19.8, +24.1]. On validation B looked clearly worse. On test the difference is not distinguishable from zero. Matching solver calls with B at update 50 does not change this. B is also not clearly better than random, and it hands back more already solved boards than A (283 vs 195 of 1,536).
- **Orientation still barely matters.** A puzzle and its mirror differ by under one expansion on average, 3 to 5% of search effort, for both A and B, before and after training. A did not learn to exploit orientation, so averaging over mirrors had nothing to fix.
- **8×8 is too noisy to call.** A minus random is +10.3 alternate A* [−15.2, +41.5] and B minus A is −14.6 [−45.0, +17.8]. Some BFS searches hit the 10,000 limit, so BFS comparisons are withheld.

Evaluating the same checkpoints on two machines gave the same puzzles (2,047 of 2,048 validation rows matched), so the test and validation numbers are comparable. The raw scores are in results/paired/heldout-*.csv and results/larger_paired/heldout-*.csv, with summaries in summary-test.json and orientation-test-*.json. The scripts refuse to overwrite saved outputs, so repeat this in a copy of the results folder:

```sh
for root in results/paired results/larger_paired; do
  for seed in 0 1 2; do
    python evaluate_transfer.py "$root" --seed "$seed" --split test
    python check_orientation.py "$root" --seed "$seed" --split test
  done
  python summarize_transfer.py "$root" --split test
done
```

### Presentation follow-ups: is it overfitting the grader or the rooms?

Three extra experiments for the final presentation. None of them change earlier results.

**1. Training rooms versus new rooms.** We re-scored the saved A* runs (results/paired, three
seeds, updates 1 to 100) on their own 32 training rooms, using the same fixed draws as the
validation curves. On the training rooms, an independent solver (BFS) rises almost exactly as
much as the training reward (2.8× versus 2.9× from update 1 to 100). On new rooms BFS rises 1.8×.
So the gap is not the generator fooling its grader; it is the generator fitting its 32 training
rooms, which is ordinary overfitting to the training data. Results: results/curves_7x7_train.

```sh
python learning_curves.py results/paired --out results/curves_7x7_train/seed0 --split train --seeds 0
```

**2. More training rooms.** Generator A trained on the first 8, 32 or 128 rooms of one shared
pool, six seeds each, scored on the same 32 new rooms (16 draws each).

| Training rooms | BFS, training rooms | BFS, new rooms (mean ± sd over seeds) |
| ---: | ---: | ---: |
| 8 | 174.8 | 166.3 ± 44.9 |
| 32 | 205.5 | 152.2 ± 44.8 |
| 128 | 197.3 | 173.4 ± 20.5 |

Random generation scores 94.7 on the same rooms. Every setting beats random. 128 rooms gives the
highest and most consistent new-room score and the smallest train-to-new gap, but the mean
difference from 32 rooms (+21.2, 4 of 6 seeds, bootstrap 95% interval −15.8 to +55.1) is within
seed noise. Results: results/data_scaling.

```sh
python data_scaling.py --out results/data_scaling --seeds 0 1 2 3 4 5
```

**3. A longer controlled shortcut.** The orientation-only stress test from above, trained for
1,000 updates instead of 150 with five seeds, reusing the scored broad corpus (`--corpus`).
A's exploitation of the left-preferring solver keeps rising on its training puzzles (4.0% gain,
of about 5.9% available) but levels off on new puzzles (2.2% of 6.1%). Scored by the original
solver, the same choices gain only 0.15%. B's averaged reward gives exactly zero, as expected by
construction. All five seeds agree (new-puzzle gains 1.9% to 2.5%). Results: results/mirror_stress_long.

```sh
python mirror_stress.py --out results/mirror_stress_long --corpus results/mirror_stress_broad \
  --layouts 128 --replicates 32 --layout-seed 20261206 --updates 1000 --seeds 0 1 2 3 4
python plot_presentation.py
```

Together: with the real solvers there is little to exploit, and the generator overfits its rooms
rather than its grader. When we build a grader with an exploitable quirk, PPO finds it, keeps
pushing it with more training, and the gain does not transfer to the original solver.

### Report follow-up: a fresh room check

We evaluated the saved room scaling models on 32 new rooms with six seeds.
The 128 room models averaged 153.2 BFS expansions versus 93.7 for random, with a
positive difference in all six seeds. But 8 rooms also worked well, and 32 rooms
fell to 102.9. So more rooms are not a guaranteed fix, and the validation ranking
was not stable on another room set.

The full [report findings](docs/report-findings.md) connect this to the room
curves, the controlled shortcut and a comparison at matching solution lengths.
[Raw results and the fixed evaluation plan](results/report_generalization) are
saved with all 12,288 puzzles. No models were retrained for this check.

![Fresh room comparison across six seeds](results/report_generalization/fresh_rooms.png)
