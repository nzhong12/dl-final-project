# Controlled mirror stress test

The original experiment stays unchanged. This addition asks whether a CNN can
learn a presentation shortcut when the solver deliberately exposes one.

Use an optional A* tie rule that prefers a player farther left among equal
f = g + h priorities. It never changes f, legal moves, or the heuristic.
Compare it with the original low-h rule on exactly the same puzzles.

Generate a fixed corpus by legal random reverse moves, then freeze it. A small
CNN chooses keep or mirror. Train this final orientation stage with one-step
PPO: A maximizes the chosen count; B maximizes the pair average. Both conditions
use the same initial weights, corpus and update budget for each of three seeds.
Both orientation scores are precomputed for both conditions; use their average
as an exact contextual-bandit baseline. B therefore has zero reward advantage
for either action. This is a positive control for the reward mechanism, not a
new full reverse-move PPO generator or proof of better puzzle generation.

Use new train/validation wall layouts, grouped under reflection and rotation.
Reserve the test split. Include all sampled puzzles; keep search limits marked.
Report completed-pair coverage, trivial outputs, original-grader transfer,
random orientation, an oracle, individual seeds and exact board examples.
Choose examples by a disclosed rule. Never tune the setup using final test data.

Alternatives considered: larger boards with the original solver (a small pilot
still had weak gaps); direct coordinate bonuses (too artificial: they are not
search effort). The user selected the controlled solver stress test.

Keep the implementation like the existing repo: ordinary functions, PyTorch,
CSV/JSON files, Matplotlib, and unittest. Save results separately.

Development pilot: 256 puzzles with make_solved_board seeds 93000 through 93255,
default 7x7 / two boxes / four walls, 100 reverse steps with seeds 84000 through
84255, cap 10000. All pairs completed. Original low-h oracle gain was 0.738%;
left-tie gain was 6.378%. This pilot motivated the rule; it is separate from
the saved validation runs and is not presented as learned performance.
