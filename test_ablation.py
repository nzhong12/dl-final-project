import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from summarize_ablation import score
from train import Generator

import torch

HERE = Path(__file__).parent


class AblationTests(unittest.TestCase):
    def test_mlp_encoder_has_the_same_heads_and_about_as_many_weights(self):
        cnn, mlp = Generator(7, "cnn"), Generator(7, "mlp")
        states, masks = torch.zeros(3, 4, 7, 7), torch.ones(3, 8, dtype=torch.bool)
        for model in (cnn, mlp):
            policy, values = model(states, masks)
            self.assertEqual(policy.probs.shape, (3, 8))
            self.assertEqual(values.shape, (3,))
        sizes = [sum(p.numel() for p in model.parameters()) for model in (cnn, mlp)]
        self.assertLess(abs(sizes[0] - sizes[1]) / sizes[0], 0.05)
        with self.assertRaises(ValueError):
            Generator(7, "transformer")

    def test_real_puzzles_skip_repeats_and_already_solved_boards(self):
        rows = [dict(key="a", already_solved="0", bfs="10", status="solved"),
                dict(key="a", already_solved="0", bfs="10", status="solved"),
                dict(key="b", already_solved="0", bfs="30", status="solved"),
                dict(key="done", already_solved="1", bfs="0", status="solved")]
        result = score(rows)
        self.assertEqual(result["real_puzzles"], 2)
        self.assertEqual(result["unique"], 3)
        self.assertEqual(result["solved_start_pct"], 25)
        self.assertEqual(result["bfs_real"], 50 / 3)
        self.assertEqual(result["bfs_mean"], 12.5)

    def test_runs_that_change_more_than_one_knob_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tiny = ["--setting", "mirror", "--layouts", "32", "--updates", "1", "--episodes", "2", "--steps", "3"]
            for name, extra in (("0", ["--entropy-coef", "0"]), ("mlp", ["--arch", "mlp"]),
                                ("slow", ["--epochs", "2"])):
                subprocess.run([sys.executable, str(HERE / "train.py"), *tiny, *extra, "--out", str(root / f"{name}-seed0")],
                               check=True, capture_output=True)
            evaluate = [sys.executable, str(HERE / "evaluate_ablation.py"), str(root), "--seed", "0", "--updates", "1"]
            subprocess.run([*evaluate, "--conditions", "0", "mlp"], check=True)
            subprocess.run([sys.executable, str(HERE / "summarize_ablation.py"), str(root), root / "report",
                            "--baseline", "0"], check=True)
            report = (root / "report" / "results.md").read_text()
            self.assertIn("| **0** (default) | cnn | 0 |", report)
            self.assertIn("| mlp | mlp | 0.01 |", report)
            (root / "eval-0.csv").unlink()
            refused = subprocess.run([*evaluate, "--conditions", "0", "slow"], capture_output=True, text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("changes more than", refused.stderr)


if __name__ == "__main__":
    unittest.main()
