# Mirror stress test implementation plan

Goal: a reproducible orientation-only positive control and readable figures.
Spec: mirror-stress-design.md. Implement in this chat using existing code style.

- [x] Add left/right A* tie rules; test shortest paths against BFS, mirrored
  solutions, reflected tie-rule equivalence, caps, and unchanged defaults.
- [x] Add a fixed-corpus orientation experiment with disjoint layouts, cached
  paired counts, one-step PPO, three paired seeds, and original-solver evaluation.
- [x] Test pair-average invariance, zero signal for B, and oracle bounds.
- [x] Run the experiment, saving configs, corpus, per-update curves and weights.
- [x] Plot the mechanism, learning curves, and paired board example.
- [x] Run all tests, inspect figures, and document measured findings and limits.

Completed two exploratory runs: 32 and 128 layouts per split, three seeds per
condition. The broader run changes the corpus seed too; retain both results.

Review focus: capped pairs cannot count as exact effort; ties and zero-move
puzzles stay included; initial weights match; validation never trains the model;
the oracle is labeled and is never reported as learned behavior.
