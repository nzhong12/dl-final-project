import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SummaryTests(unittest.TestCase):
    def test_capped_counts_are_not_reported_as_completed_effort(self):
        graders = ('train_astar', 'mirror_astar', 'alternate_astar', 'bfs', 'fifo_astar')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in range(3):
                with (root / f'heldout-{seed}.csv').open('w', newline='') as file:
                    writer = None
                    for condition in ('random', 'single_100', 'mirror_100', 'mirror_50'):
                        for layout in range(32):
                            for rep in range(16):
                                capped = condition == 'mirror_100'
                                row = dict(seed=seed, layout=layout, rep=rep, condition=condition,
                                           puzzle_key=f'{layout}:{rep}', shortest_moves='' if capped else 3)
                                for g in graders:
                                    row[g] = 10000 if capped else 10
                                    row[g + '_status'] = 'node_limit' if capped else 'solved'
                                if writer is None:
                                    writer = csv.DictWriter(file, fieldnames=row.keys())
                                    writer.writeheader()
                                writer.writerow(row)
                for setting in ('single', 'mirror'):
                    run = root / f'{setting}-{seed}'
                    run.mkdir()
                    (run / 'metrics.jsonl').write_text(''.join(json.dumps(dict(
                        update=i, solver_calls=32, mean_reward=10)) + '\n' for i in range(1, 101)))
            script = Path(__file__).with_name('summarize_transfer.py')
            subprocess.run([sys.executable, str(script), str(root), "--split", "test"], check=True)
            report = json.loads((root / 'summary-test.json').read_text())
            self.assertIsNone(report['mirror_100']['solvers']['bfs']['mean'])
            self.assertEqual(report['mirror_100']['solvers']['bfs']['completion_fraction'], 0)
            self.assertIsNone(report['mirror_100']['shortest_mean_solved'])
            self.assertIsNone(report['contrasts']['mirror_100_vs_single_100']['bfs']['mean_diff'])
            self.assertEqual(report['single_100']['solvers']['bfs']['mean'], 10)
            self.assertEqual(report['contrasts']['single_100_vs_random']['bfs']['mean_diff'], 0)
