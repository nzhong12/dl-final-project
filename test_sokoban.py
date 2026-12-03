import unittest

from board import (OPPOSITE, encode, forward_move, layout_key, legal_reverse_actions,
                   mirror, mirror_moves, parse_board, render, replay, reverse_move)
from generate import make_solved_board, random_puzzle
from pilot import make_pools
from reward import grade
from solve import solve


class SokobanTests(unittest.TestCase):
    def test_push_and_blocked_push(self):
        board = parse_board("#####\n#@$.#\n#####")
        pushed = forward_move(board, "R")
        self.assertTrue(pushed.solved)
        self.assertIsNone(forward_move(pushed, "R"))
        self.assertIsNone(forward_move(board, "U"))
        self.assertEqual(parse_board(render(board)), board)

    def test_reverse_moves_really_are_invertible(self):
        for seed in range(20):
            board = make_solved_board(seed)
            for _ in range(12):
                actions = legal_reverse_actions(board)
                for action in actions:
                    after = reverse_move(board, action)
                    self.assertEqual(forward_move(after, OPPOSITE[action[-1]]), board)
                if actions:
                    board = reverse_move(board, actions[(seed + _) % len(actions)])

    def test_generated_solutions_and_mirrors(self):
        for seed in range(60):
            start = make_solved_board(seed)
            puzzle = random_puzzle(start, 80, seed + 100)
            self.assertEqual(replay(puzzle.board, puzzle.solution), start)
            self.assertEqual(replay(mirror(puzzle.board), mirror_moves(puzzle.solution)), mirror(start))
            self.assertEqual(mirror(mirror(puzzle.board)), puzzle.board)
            self.assertEqual(puzzle, random_puzzle(start, 80, seed + 100))
            self.assertEqual(len(encode(puzzle.board)), 4)

    def test_astar_bfs_and_mirror_agree_on_solution_length(self):
        for seed in range(12):
            puzzle = random_puzzle(make_solved_board(seed, size=6, inner_walls=2), 50, seed)
            results = [solve(puzzle.board), solve(puzzle.board, "bfs"), solve(mirror(puzzle.board)),
                       solve(puzzle.board, tie_break="fifo")]
            self.assertTrue(all(result.status == "solved" for result in results))
            self.assertEqual(len({len(result.solution) for result in results}), 1)
            self.assertTrue(replay(puzzle.board, results[0].solution).solved)

    def test_limits_are_not_unsolvability(self):
        board = parse_board("#####\n#@$.#\n#####")
        self.assertEqual(solve(board, max_expansions=0).status, "node_limit")
        result = solve(board, max_expansions=1)
        self.assertEqual(result.status, "solved")
        self.assertEqual(result.expanded, 1)
        self.assertEqual(result.solution, "R")
        capped = grade(board, "mirror", max_expansions=0)
        self.assertFalse(capped.usable)
        self.assertEqual(capped.reward, 0)

    def test_unsolvable_board_exhausts(self):
        board = parse_board("#####\n#$@.#\n#####")
        self.assertEqual(solve(board).status, "exhausted")

    def test_average_reward_is_reflection_invariant(self):
        for seed in range(6):
            board = random_puzzle(make_solved_board(seed), 60, seed + 20).board
            single = grade(board, "single")
            paired = grade(board, "mirror")
            self.assertEqual(single.reward, paired.searches[0].expanded)
            self.assertEqual(paired.reward, sum(r.expanded for r in paired.searches) / 2)
            self.assertEqual(paired.reward, grade(mirror(board), "mirror").reward)

    def test_layout_splits_do_not_overlap(self):
        pools = make_pools(7, 8, 7, 2, 4)
        ids = [row["layout_id"] for rows in pools.values() for row in rows]
        self.assertEqual(len(ids), len(set(ids)))
        board = make_solved_board(42)
        self.assertEqual(layout_key(board), layout_key(mirror(board)))

    def test_mirror_can_change_effort_without_changing_solution_length(self):
        board = parse_board("#######\n#  *  #\n# ##@##\n#     #\n# $  ##\n#  .  #\n#######")
        original, reflected = solve(board), solve(mirror(board))
        self.assertEqual(len(original.solution), len(reflected.solution))
        self.assertNotEqual(original.expanded, reflected.expanded)
        self.assertEqual(grade(board, "mirror").reward, grade(mirror(board), "mirror").reward)


if __name__ == "__main__":
    unittest.main()
