Puzzle picture assets

Illustrative matched examples, not evidence that one method wins. No retraining or new experiment scores.
Blue circle: player. Orange square: box. Green dot: goal; a dot on a box means it is on a goal.

The top comparison uses existing validation rows for random generation and A at update 100.
The entropy comparison uses existing ablation evaluation rows, which are on separate held-out rooms.
The two rows are separate comparisons; do not compare top-to-bottom as a controlled change.
The ablation CSV stores mirror-canonical boards. We restore the room orientation using walls/goals,
then verify the displayed board reproduces the saved BFS count. Ambiguous orientations are skipped.
All four solutions were replayed; A* and BFS agree on optimal move length.

Selection: fixed seed 0 and update 100; distinct nontrivial boards from a shared room and draw.
Choose the pair minimizing summed relative distance to the groups' median BFS counts.
Original comparison excludes fewer than two solution moves; ablation excludes already-solved outputs.
No rule requires the trained or higher-entropy example to look harder or win.

Use aggregate tables for claims about diversity or difficulty. Individual pictures illustrate board changes.
Talking points: shortest solution length and search effort are different measurements.
A larger entropy bonus encourages more random action choices; it does not guarantee each sampled puzzle is harder.
Variety is a property of many generated boards, so use the ablation diversity plot for that claim.
The original A* results do not prove cheating occurred. The greedy study shows a real orientation effect,
but mirror averaging did not consistently improve transfer across its three training seeds.

Reproduce: python puzzle_pictures.py
Redraw the corrected reward diagram: python plot_transfer.py results/paired figures/reward-flow.png --saved-example
