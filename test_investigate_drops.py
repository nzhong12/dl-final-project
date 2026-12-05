import unittest

from investigate_drops import diagnostics


class DropTests(unittest.TestCase):
    def test_solved_starts_unknown_lengths_caps_and_repeats_stay_separate(self):
        def row(key, length, effort, status='solved'):
            return dict(puzzle_key=key, shortest_moves=length, bfs=str(effort), bfs_status=status)
        rows = [row('done','0',0), row('repeat','2',10), row('repeat','2',20),
                row('capped','4',10000,'node_limit'), row('unknown','',10000,'node_limit')]
        result = diagnostics(rows)
        self.assertEqual(result['known_lengths'],4)
        self.assertEqual(result['mean_length'],2)
        self.assertEqual(result['solved_start_pct'],20)
        self.assertEqual(result['unique'],4)
        self.assertEqual(result['bfs_incomplete'],2)
        self.assertEqual(result['positive_count'],3)
        self.assertEqual(result['positive_bfs_mean'],15)
        self.assertEqual(result['unique_positive_bfs_mean'],10)
