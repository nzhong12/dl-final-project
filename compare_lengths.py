"""compare search effort after giving both generators the same length mix."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

GRADERS = ('alternate_astar', 'fifo_astar', 'bfs')
CONDITIONS = ('single_100', 'mirror_100')


def compare(rows, min_count=5, by_layout=False, unique=False):
    groups, totals, seen = defaultdict(list), defaultdict(int), set()
    for row in rows:
        condition = row['condition']
        if condition not in CONDITIONS:
            continue
        seed = int(row['seed'])
        key = seed, condition, row['puzzle_key']
        if unique and key in seen:
            continue
        seen.add(key)
        totals[seed, condition] += 1
        # compare positive lengths with completed scores from every eval solver
        if not row['shortest_moves'] or int(row['shortest_moves']) == 0:
            continue
        if any(row[g + '_status'] != 'solved' for g in GRADERS):
            continue
        stratum = (row['layout'] if by_layout else 'all', int(row['shortest_moves']))
        groups[seed, stratum, condition].append(row)
    cells = []
    for seed, stratum in sorted({(seed, stratum) for seed, stratum, _ in groups}):
        a, b = [groups[seed, stratum, c] for c in CONDITIONS]
        if min(len(a), len(b)) < min_count:
            continue
        # overlap weights give both methods exactly the same length distribution
        weight = min(len(a), len(b))
        cell = dict(seed=seed, layout=stratum[0], length=stratum[1], n_a=len(a), n_b=len(b), weight=weight,
                    unique_a=len({r['puzzle_key'] for r in a}), unique_b=len({r['puzzle_key'] for r in b}))
        for g in GRADERS:
            for label, data in [('a', a), ('b', b)]:
                values = [int(r[g]) for r in data]
                cell[f'{g}_{label}_mean'] = mean(values)
                cell[f'{g}_{label}_median'] = median(values)
        cells.append(cell)
    result = {'min_count': min_count, 'match_layout': by_layout, 'unique_only': unique, 'seeds': {}}
    for seed in sorted({seed for seed, _ in totals}):
        selected = [c for c in cells if c['seed'] == seed]
        mass = sum(c['weight'] for c in selected)
        stats = dict(strata=len(selected), overlap_weight=mass,
                     total_a=totals[seed, CONDITIONS[0]], total_b=totals[seed, CONDITIONS[1]],
                     retained_a=sum(c['n_a'] for c in selected), retained_b=sum(c['n_b'] for c in selected), solvers={})
        for g in GRADERS:
            a = sum(c['weight'] * c[f'{g}_a_mean'] for c in selected) / mass if mass else None
            b = sum(c['weight'] * c[f'{g}_b_mean'] for c in selected) / mass if mass else None
            stats['solvers'][g] = {'a': a, 'b': b, 'b_minus_a': b-a if mass else None,
                                   'b_percent_change': 100 * (b/a-1) if a else None}
        result['seeds'][str(seed)] = stats
    return result, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in args.seeds:
        with (args.root / f'validation-{seed}.csv').open() as f:
            rows.extend(csv.DictReader(f))
    reports = {}
    for name, threshold, layout, unique in [('length', 5, False, False),
                                            ('layout_length', 2, True, False),
                                            ('unique_length', 5, False, True),
                                            ('unique_layout_length', 2, True, True)]:
        report, cells = compare(rows, threshold, layout, unique)
        reports[name] = report
        with (args.out / f'{name}.csv').open('w', newline='') as f:
            if cells:
                writer = csv.DictWriter(f, fieldnames=cells[0])
                writer.writeheader()
                writer.writerows(cells)
    (args.out / 'summary.json').write_text(json.dumps(reports, indent=2) + '\n')
    lines = ['Same solution length comparison', '',
             'A uses the original reward. B uses the mirror average.',
             'We compare positive solution lengths with at least five samples from each model within a seed.',
             'Each length gets weight min(A count, B count). Both models get the same weights.',
             'These are weighted means on shared lengths, not medians or results for all generated puzzles.',
             'Only puzzles solved by all three evaluation solvers enter this comparison.', '',
             'Seed | A BFS | B BFS | B change | A samples kept | B samples kept']
    for seed, r in reports['length']['seeds'].items():
        g = r['solvers']['bfs']
        if g['a'] is not None:
            lines.append(f"{seed} | {g['a']:.1f} | {g['b']:.1f} | {g['b_percent_change']:+.1f}% | "
                         f"{r['retained_a']}/{r['total_a']} | {r['retained_b']}/{r['total_b']}")
    lines += ['', 'The JSON also checks matching layout and length, and counting each puzzle configuration once.',
              'Layout matching uses at least two samples per model per group and can keep much less data.',
              'This is a diagnostic analysis. Conditioning on solution length after training does not prove a causal benefit.',
              'Keep the original overall comparison too. No significance test is claimed.']
    (args.out / 'results.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
