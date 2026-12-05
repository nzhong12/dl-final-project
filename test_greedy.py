import unittest
from unittest.mock import patch

import torch

from board import mirror, parse_board, replay
from generate import make_solved_board, random_puzzle
from reward import grade
from solve import solve
from train import Generator, collect
from run_greedy import score, summarize


class GreedyTests(unittest.TestCase):
    def test_solutions_are_legal_but_not_assumed_shortest(self):
        for seed in range(30):
            board = random_puzzle(make_solved_board(seed), 80, seed + 100).board
            shortest = solve(board)
            for target in (board, mirror(board)):
                result = solve(target, method="greedy")
                self.assertEqual(result.status, "solved")
                self.assertTrue(replay(target, result.solution).solved)
                self.assertGreaterEqual(len(result.solution), len(shortest.solution))
            # Reflecting the direction order too removes presentation asymmetry.
            self.assertEqual(solve(board, method="greedy", order="LURD").expanded,
                             solve(mirror(board), method="greedy", order="RULD").expanded)

    def test_caps_and_mirror_reward(self):
        board = parse_board("#####\n#@$.#\n#####")
        self.assertEqual(solve(board, method="greedy", max_expansions=0).status, "node_limit")
        self.assertFalse(grade(board, "mirror", method="greedy", max_expansions=0).usable)
        for seed in range(10):
            board = random_puzzle(make_solved_board(seed), 80, seed + 10).board
            result = grade(board, "mirror", method="greedy")
            self.assertEqual(result.reward, grade(mirror(board), "mirror", method="greedy").reward)
            self.assertEqual(result.reward, sum(r.expanded for r in result.searches) / 2)

    def test_full_generator_uses_requested_grader(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        model = Generator(7)
        starts = [make_solved_board(i) for i in range(8)]
        with patch("train.grade", wraps=grade) as grader:
            batch, grades = collect(model, starts, 20, "mirror", 10000, method="greedy")
        self.assertTrue(all(call.kwargs["method"] == "greedy" for call in grader.call_args_list))
        self.assertIsNotNone(batch)
        self.assertEqual(sum(len(g.searches) for g in grades), 16)

    def test_evaluation_keeps_capped_counts_out_of_effort_means(self):
        board = parse_board("#####\n#@$.#\n#####")
        row = {"puzzle_key": "example", **score(board, 0)}
        stats = summarize([row], "mirror")
        self.assertEqual(stats["reward"], 0)
        self.assertEqual(stats["greedy_pairs"], 0)
        self.assertIsNone(stats["greedy_pair_mean"])
        self.assertIsNone(stats["shortest_moves"])
        self.assertEqual(stats["astar_completed"], 0)


if __name__ == "__main__":
    unittest.main()
