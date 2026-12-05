import unittest

import torch

from board import mirror, parse_board, replay
from generate import make_solved_board, random_puzzle
from solve import solve
from mirror_stress import OrientationPolicy, action_rewards, evaluate, tensors, train_step


class DirectionalSearchTests(unittest.TestCase):
    def test_directional_ties_keep_optimal_solutions(self):
        for seed in range(24):
            board = random_puzzle(make_solved_board(seed, size=6, inner_walls=2),
                                  60, seed + 100).board
            reference = solve(board, method="bfs")
            for rule in ("left", "right"):
                result = solve(board, tie_break=rule)
                self.assertEqual(result.status, "solved")
                self.assertEqual(len(result.solution), len(reference.solution))
                self.assertTrue(replay(board, result.solution).solved)
            left = solve(board, tie_break="left", order="LURD")
            reflected = solve(mirror(board), tie_break="right", order="RULD")
            self.assertEqual(left.expanded, reflected.expanded)

    def test_directional_rule_respects_cap(self):
        board = parse_board("#####\n#@$.#\n#####")
        self.assertEqual(solve(board, tie_break="left", max_expansions=0).status,
                         "node_limit")


class OrientationTests(unittest.TestCase):
    def test_average_is_invariant_and_has_no_orientation_advantage(self):
        counts = torch.tensor([[20., 100.], [0., 0.], [12., 12.]])
        rewards = action_rewards(counts, "mirror")
        torch.testing.assert_close(rewards, action_rewards(counts.flip(1), "mirror"))
        self.assertEqual((rewards - counts.mean(1, keepdim=True)).abs().sum(), 0)
        torch.testing.assert_close(action_rewards(counts, "single"), counts)

    def test_mirror_training_stays_random_and_oracle_bounds_expected_score(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        model = OrientationPolicy(6)
        states = torch.rand(12, 4, 6, 6)
        counts = torch.rand(12, 2) * 100
        data = states, {"stress": counts, "original": counts}
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        train_step(model, optimizer, data, "mirror", 12, 4)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
        metrics = evaluate(model, data, "single")
        self.assertAlmostEqual(metrics["stress_emitted"], metrics["stress_average"], places=5)
        self.assertLessEqual(metrics["stress_emitted"], metrics["stress_oracle"])

    def test_caps_are_excluded_not_treated_as_exact_counts(self):
        board = "#####\n#@$.#\n#####"
        searches = {f"{name}_{i}": {"status": "solved", "expanded": 1}
                    for name in ("stress", "original") for i in (0, 1)}
        good = {"split": "valid", "board": board, "searches": searches}
        capped = {**good, "searches": {**searches, "stress_0": {"status": "node_limit", "expanded": 1}}}
        self.assertEqual(len(tensors([good, capped], "valid")[0]), 1)
        with self.assertRaises(ValueError):
            tensors([capped], "valid")


if __name__ == "__main__":
    unittest.main()
