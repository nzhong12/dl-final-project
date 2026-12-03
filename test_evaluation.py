import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from board import parse_board
from check_orientation import orientation_scores, run
from evaluate_transfer import score
from train import Generator


class EvaluationTests(unittest.TestCase):
    def test_fifo_solves_and_keeps_limits_separate(self):
        board = parse_board('#####\n#@$.#\n#####')
        solved = score(board, 100)
        self.assertEqual(solved['fifo_astar_status'], 'solved')
        self.assertEqual(solved['shortest_moves'], 1)
        limited = score(board, 0)
        self.assertEqual(limited['fifo_astar_status'], 'node_limit')
        self.assertIsNone(limited['shortest_moves'])
        gaps = orientation_scores(board, 0)
        self.assertIsNone(gaps['relative_gap'])
        self.assertIsNone(gaps['absolute_gap'])

    def test_orientation_uses_both_models_and_saved_horizon(self):
        start = '#####\n#@ *#\n#   #\n#   #\n#####'
        pools = {'valid': [{'board': start, 'seed': 8, 'layout_id': 'room'}]}
        shapes = []
        def generate(model, board, noise):
            shapes.append(tuple(noise.shape))
            return [board] * noise.shape[1]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for setting in ('single', 'mirror'):
                path = root / f'{setting}-0'
                path.mkdir()
                (path / 'layouts.json').write_text(json.dumps(pools))
                cfg = dict(setting=setting, seed=0, size=5, steps=7, max_expansions=21)
                torch.save(dict(config=cfg, update=1, model=Generator(5).state_dict()), path / 'generator_0001.pt')
            with patch('check_orientation.generate', side_effect=generate):
                run(root, 0, updates=[1], replicates=2)
            self.assertEqual(shapes, [(7, 2, 8), (7, 2, 8)])
            with (root / 'orientation-valid-0.csv').open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual({row['setting'] for row in rows}, {'single', 'mirror'})
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(float(row['absolute_gap']) == 0 for row in rows))
            with self.assertRaises(FileExistsError):
                run(root, 0, updates=[1], replicates=2)
