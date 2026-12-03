import importlib.util
import unittest

from board import REVERSE_ACTIONS, legal_reverse_actions, parse_board, reverse_move
from generate import make_solved_board
from reward import grade

if importlib.util.find_spec("torch"):
    import torch
    from train import Generator, collect, update
else:
    torch = None


@unittest.skipIf(torch is None, "training tests require PyTorch")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_rewards_and_masks_follow_the_sampled_episode(self):
        model = Generator(7)
        starts = [make_solved_board(seed) for seed in range(8)]
        # A solved board with no moves should be graded but produce no transitions.
        stuck = parse_board("#######\n#@# * #\n#######\n#######\n#######\n#######\n#######")
        starts.insert(1, stuck)
        for setting in ("single", "mirror"):
            batch, grades = collect(model, starts, 1, setting, 1000)
            active = [i for i, board in enumerate(starts) if legal_reverse_actions(board)]
            self.assertEqual(len(batch.actions), len(active))
            for j, i in enumerate(active):
                legal = legal_reverse_actions(starts[i])
                self.assertEqual(batch.masks[j].tolist(), [a in legal for a in REVERSE_ACTIONS])
                action = REVERSE_ACTIONS[batch.actions[j].item()]
                expected = grade(reverse_move(starts[i], action), setting, max_expansions=1000)
                self.assertEqual(batch.returns[j].item(), expected.reward)
                self.assertEqual(len(grades[i].searches), len(expected.searches))
            empty, scores = collect(model, [stuck], 2, setting, 1000)
            self.assertIsNone(empty)
            self.assertEqual(scores[0].reward, 0)

    def test_ppo_updates_the_policy_using_recorded_masks(self):
        model = Generator(7)
        starts = [make_solved_board(seed) for seed in range(12)]
        batch, _ = collect(model, starts, 15, "single", 1000)
        policy, _ = model(batch.states, batch.masks)
        torch.testing.assert_close(policy.log_prob(batch.actions), batch.log_probs)
        self.assertTrue((policy.probs[~batch.masks] == 0).all())
        previous = model.policy.weight.detach().clone()
        update(model, torch.optim.Adam(model.parameters(), lr=3e-4), batch, 2, 32)
        self.assertFalse(torch.equal(previous, model.policy.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
