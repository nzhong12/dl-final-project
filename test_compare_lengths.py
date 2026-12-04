import unittest
from compare_lengths import compare, GRADERS


def row(condition, length, effort, key, layout='room'):
    return dict(seed='0', condition=condition, shortest_moves=str(length), puzzle_key=key, layout=layout,
                **{g: str(effort) for g in GRADERS}, **{g+'_status': 'solved' for g in GRADERS})


class MatchingTests(unittest.TestCase):
    def test_equal_weights_remove_different_length_mix(self):
        rows = [row('single_100',1,10,str(i)) for i in range(9)]
        rows += [row('single_100',2,100,'long')]
        rows += [row('mirror_100',1,10,'short')]
        rows += [row('mirror_100',2,100,str(i)) for i in range(9)]
        report, cells = compare(rows, min_count=1)
        g=report['seeds']['0']['solvers']['bfs']
        self.assertEqual(g['a'],55)
        self.assertEqual(g['b'],55)
        self.assertEqual(sum(c['weight'] for c in cells),2)

    def test_no_matching_layout_and_caps_are_excluded(self):
        rows=[row('single_100',2,10,'a','left'),row('mirror_100',2,20,'b','right')]
        report, cells=compare(rows,1,by_layout=True)
        self.assertFalse(cells)
        self.assertIsNone(report['seeds']['0']['solvers']['bfs']['a'])
        rows[1]['bfs_status']='node_limit'
        self.assertFalse(compare(rows,1)[1])

    def test_duplicates_and_solved_starts_do_not_create_support(self):
        rows=[row('single_100',1,10,'a')]*5+[row('mirror_100',1,20,'b')]*5
        rows += [row('single_100',0,0,'done'),row('mirror_100',0,0,'done')]
        self.assertEqual(len(compare(rows,5)[1]),1)
        self.assertFalse(compare(rows,5,unique=True)[1])
