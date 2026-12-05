import unittest

from learning_curves import GRADERS, reward_score, summarize


class CurveTests(unittest.TestCase):
    def test_reward_matches_each_training_rule(self):
        row = dict(train_astar=10, mirror_astar=30, train_astar_status='solved', mirror_astar_status='solved')
        self.assertEqual(reward_score(row, 'single'), 10)
        self.assertEqual(reward_score(row, 'mirror'), 20)
        row['mirror_astar_status'] = 'node_limit'
        self.assertEqual(reward_score(row, 'single'), 10)
        self.assertEqual(reward_score(row, 'mirror'), 0)

    def test_incomplete_scores_are_separate_from_means(self):
        def row(key, count):
            return dict(puzzle_key=key, shortest_moves=2, train_astar=count, mirror_astar=count,
                        train_astar_status='solved', mirror_astar_status='solved',
                        **{g:count for g in GRADERS}, **{g+'_status':'solved' for g in GRADERS})
        a, b = row('a', 10), row('b', 10000)
        b['bfs_status'] = 'node_limit'
        stats = summarize([a,b], 'single')
        self.assertEqual(stats['bfs'], 10)
        self.assertEqual(stats['bfs_completed'], 1)
        self.assertEqual(stats['incomplete_fraction'], 0.5)
        self.assertEqual(stats['alternate_astar'], 5005)
