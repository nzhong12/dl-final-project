import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from board import layout_key, parse_board
from report_generalization import CONDITIONS, SOLVERS, fresh_rooms, interval, matched, summarize


def row(length, effort, status='solved'):
    return {'shortest_moves': length, **{g: effort for g in SOLVERS},
            **{g + '_status': status for g in SOLVERS}}


class ReportChecks(unittest.TestCase):
    def test_pairing_removes_shared_room_effect(self):
        rooms = np.array([[10, 100, 1000], [20, 200, 2000]])
        self.assertEqual(interval((rooms + 7) - rooms, repeats=200), [7, 7])

    def test_length_matching_uses_overlap_and_minimum_counts(self):
        a = [row(0, 1), row(2, 10), row(2, 30), row(9, 500)]
        b = [row(2, 5), row(3, 99)]
        self.assertEqual(matched(a, b, 'bfs'), (15, 1))

    def test_capped_search_is_not_an_exact_score(self):
        self.assertEqual(matched([row(2, 10000, 'limit')], [row(2, 5)], 'bfs'), (0, 0))

    def test_summary_withholds_capped_comparison(self):
        rows = [dict(row(2, 10000, 'limit'), seed=0, layout='one',
                     condition=c, puzzle_key=c) for c in CONDITIONS]
        with tempfile.TemporaryDirectory() as tmp:
            result = summarize(rows, Path(tmp))
            stat = result['comparisons']['rooms128_minus_rooms32']['bfs']
            self.assertIn('withheld', stat)
            self.assertIsNone(stat['length_matched']['difference'])

    def test_fresh_rooms_exclude_saved_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = fresh_rooms(root, 3, 42)
            (root / 'layouts.json').write_text(json.dumps({'test': first}))
            second = fresh_rooms(root, 3, 42)
            keys = lambda rooms: {layout_key(parse_board(r['board'])) for r in rooms}
            self.assertFalse(keys(first) & keys(second))
            self.assertEqual(second, fresh_rooms(root, 3, 42))


if __name__ == '__main__':
    unittest.main()
