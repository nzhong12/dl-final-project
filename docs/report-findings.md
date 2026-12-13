# What we can say in the report

The useful result is a distinction between fitting the rooms and exploiting the
solver. Those are different problems, even if both look like a gap between the
training score and evaluation.

## 1. The original mirror fix did not give a consistent gain

Our A* generators improved on random generation, but mirror averaging did not
consistently beat a single reward. The measured A* orientation effect was small.
That limits what this experiment can tell us about fixing reward exploitation.
It does not show that averaging never helps.

The training room curves add context. BFS grew about 2.8 times on training rooms,
close to the reward's 2.9 times increase, versus about 1.8 times on validation
rooms. That is consistent with room overfitting. It is not enough to rule out all
solver dependence. These ratios start at update 1, after one training update.

## 2. We checked the room scaling result on genuinely new rooms

We froze all 18 saved A* models from the 8, 32 and 128 room experiment. No new
training, tuning or checkpoint selection. Each of six seeds generated 16 puzzles
on each of 32 fresh rooms. Random generation used the same sampling draws.
That gives 12,288 evaluated puzzles, including the random baselines. All searches
finished within their limits.

The new rooms exclude every saved layout split in the source checkout, counting
rotations and mirrors as the same layout. The plan and checkpoint hashes were
saved before scoring. This is an additional evaluation after we had already seen
the validation results, not a new training experiment or a preregistered study.

| Training rooms | Validation BFS | Fresh room BFS | Fresh room distinct puzzles per 512 | Already solved |
| --- | ---: | ---: | ---: | ---: |
| Random | 94.7 | 93.7 | 396.5 | 21.2% |
| 8 | 166.3 | 156.4 | 257.5 | 16.0% |
| 32 | 152.2 | 102.9 | 177.5 | 22.4% |
| 128 | 173.4 | 153.2 | 227.7 | 12.9% |

The 128 room models beat random by 59.5 BFS expansions. The paired 95% bootstrap
interval is +17.3 to +111.9, and all six seeds have a positive difference. The 8
room models also beat random in all six seeds, by 62.6 on average, with an interval
of +15.2 to +123.1. The 32 room models are not clearly above random on this set.

128 rooms beat 32 by 50.3 expansions in five of six seeds, but the interval is
still wide, from -13.3 to +114.7. We should call this promising, not established.
The 8 room result also means there is no simple pattern where more rooms always
produce harder puzzles. The exact rooms and the optimization run matter too.
Training uses the same update budget, so larger pools also mean fewer expected
visits per room. This experiment does not isolate those effects.

The intervals resample training seeds and evaluation rooms, keeping conditions
paired. They do not treat thousands of puzzles as independent training runs.
There are only six training seeds and one training room pool. Other solvers and
length controls are secondary analyses, not separate confirmatory discoveries.

## 3. More search is not just another name for a longer solution

We also compared outputs with the same positive shortest solution length within
each room and seed. Each shared length gets the smaller count from the two groups
as its weight. We compare group means rather than choosing favorable puzzles.

For 128 versus 32 rooms, the raw BFS difference is +50.3. On the overlapping
lengths it is +10.9. The control uses 176 to 265 matched pairs per seed out of 512
samples per condition. That smaller difference suggests solution length and the
mix of outputs matter, but it does not tell us what fraction of the raw difference
is caused by length. Matching changes the evaluated population and removes
trivial puzzles. This is a descriptive check, without a confidence interval.

For 128 rooms versus random, the corresponding matched difference is +10.6.
That leaves a positive descriptive difference after length matching, but we
should not call it a proven improvement in human puzzle quality.

## 4. The controlled shortcut answers a separate question

The existing long stress test deliberately supplies an orientation biased grader.
PPO learns about a 2.2% gain on new puzzles under that grader, compared with about
0.15% under the original solver. This shows learning a specific scoring quirk in
a controlled task. The policy only chooses orientation; it does not generate a
new puzzle. B's zero orientation bonus follows from the averaging rule itself.

Together, these experiments support a more careful conclusion: learning can
transfer, averaging is not automatically useful, and apparent reward overfitting
needs controls for the training data as well as the grader. We found no consistent
mirror benefit in the full generator. We did find a learnable shortcut when we
introduced a clear scoring bias.

## What to do next

Use this evidence in the report rather than starting another broad search for a
winning setting. The next separate study would vary the training room pool across
seeds, keep solver compute matched, and test one cheap intervention such as
randomizing orientation during scoring. It needs a fresh evaluation set again.

Raw rows, seed summaries, the fixed plan and figures are in
[results/report_generalization](../results/report_generalization). The prior
validation numbers come from results/data_scaling/aggregate.json. The controlled
shortcut results are in results/mirror_stress_long.

To reproduce the new evaluation without changing the rooms:

```sh
python report_generalization.py --out results/report_repeat --rooms-from results/report_generalization/layouts.json
python plot_report_generalization.py results/report_repeat
```

The script refuses to overwrite an existing output folder. The saved run used
Python 3.11, PyTorch 2.15.0 and NumPy 2.4.6 on CPU. Full platform details and
checkpoint hashes are in plan.json. The evaluation took about 33 seconds on this
machine, excluding setup, dependency installation and analysis. No training was
run for this follow-up.
