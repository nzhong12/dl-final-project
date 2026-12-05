# Full generator with a greedy grader

Requested experiment: train the existing A and B generators once each on 7x7
boards, replacing the training A* with greedy best-first search. Keep the CNN,
PPO, reverse moves, two boxes, four walls, 60 steps, 100 updates, 32 episodes per
update and initialization seed 0 identical. Use 32 layouts per split with a new
layout seed (20261207). No directional tie rule and no separate flip classifier.

Greedy searches by h alone, with insertion-order ties and first-discovery graph
deduplication. It uses the existing box-goal Manhattan matching heuristic. It
returns valid solutions but does not guarantee shortest ones. Use A* and BFS to
measure shortest length. Keep A* the default for all existing commands.

A gets the emitted board's greedy effort. B gets the average greedy effort on
the board and its mirror. Incomplete reward searches yield zero, as before.
Both get 3200 training episodes. B makes twice as many solver calls; additionally
compare B at update 50 with A at 100 to match calls, and report actual costs.

Before training, measure A* and greedy mirror gaps on fixed random validation
puzzles. Report average per-puzzle relative gap, absolute gap, maximum gap and
oracle selection gain separately. They are different statistics; do not promise
to reproduce another implementation's 6% or 1000-state example.

Evaluate checkpoints 0, 20, 40, 50, 60, 80, 100 on fixed validation layouts and
shared sampling noise. Include random generation, greedy pairs, another greedy
move order, original A*, BFS, optimal move length, mirror-deduplicated diversity,
trivial outputs, and completion rates. Save boards and raw counts. Never count
capped searches as completed effort. Final test layouts remain untouched.

Plot mirror sensitivity, learning/transfer, diversity/triviality, and an actual
mirrored board pair. This single seed is a pilot, whichever reward wins.

Checks: legal greedy solutions, caps, reward reflection invariance, full-generator
grader propagation, A*/BFS optimal-length agreement, disjoint splits and matched
initial weights. Preserve all earlier experiments and local changes.
