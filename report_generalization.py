"""check the saved room scaling models on fresh rooms, without more training."""
import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from board import REVERSE_ACTIONS, layout_key, parse_board, puzzle_key, render
from evaluate_transfer import generate, score
from generate import make_solved_board
from train import Generator

SOLVERS = ('train_astar', 'alternate_astar', 'fifo_astar', 'bfs')
CONDITIONS = ('random', 'rooms8', 'rooms32', 'rooms128')


def fresh_rooms(root, count, seed):
    # exclude every saved split, including old tests and stress experiments
    seen = set()
    for path in root.rglob('layouts.json'):
        pools = json.loads(path.read_text())
        for rooms in pools.values():
            for item in rooms:
                seen.add(layout_key(parse_board(item['board'])))
    rng = random.Random(seed)
    rooms = []
    for _ in range(100000):
        board_seed = rng.randrange(2**32)
        board = make_solved_board(board_seed, 7, 2, 4)
        key = layout_key(board)
        if key in seen:
            continue
        seen.add(key)
        rooms.append({'seed': board_seed, 'board': render(board),
                      'layout_id': hashlib.sha256(key.encode()).hexdigest()[:16]})
        if len(rooms) == count:
            return rooms
    raise ValueError('could not find enough fresh rooms')


def interval(matrix, repeats=10000):
    # resample paired seeds and rooms, not individual correlated puzzles
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('expected a complete seed by room matrix')
    rng = np.random.default_rng(412)
    seeds = rng.integers(a.shape[0], size=(repeats, a.shape[0]))
    rooms = rng.integers(a.shape[1], size=(repeats, a.shape[1]))
    samples = a[seeds[:, :, None], rooms[:, None, :]].mean(axis=(1, 2))
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def matched(left, right, solver):
    # match positive optimal lengths within a seed and room, with equal mass
    groups = []
    for rows in (left, right):
        buckets = defaultdict(list)
        for row in rows:
            if row['shortest_moves'] and all(row[g + '_status'] == 'solved' for g in SOLVERS):
                buckets[row['shortest_moves']].append(row[solver])
        groups.append(buckets)
    total = delta = 0
    for length in groups[0].keys() & groups[1].keys():
        a, b = groups[0][length], groups[1][length]
        weight = min(len(a), len(b))
        total += weight
        delta += weight * (mean(a) - mean(b))
    return delta, total


def summarize(rows, out):
    seeds = sorted({r['seed'] for r in rows})
    rooms = sorted({r['layout'] for r in rows})
    groups = defaultdict(list)
    for row in rows:
        groups[row['condition'], row['seed'], row['layout']].append(row)
    result = {'conditions': {}, 'comparisons': {}}
    for condition in CONDITIONS:
        selected = [r for r in rows if r['condition'] == condition]
        per_seed = []
        for seed in seeds:
            part = [r for r in selected if r['seed'] == seed]
            values = {'seed': seed, 'unique': len({r['puzzle_key'] for r in part}),
                      'solved_fraction': mean(r['shortest_moves'] == 0 for r in part)}
            for solver in SOLVERS:
                done = [r[solver] for r in part if r[solver + '_status'] == 'solved']
                values[solver] = mean(done) if len(done) == len(part) else None
            per_seed.append(values)
        result['conditions'][condition] = {'count': len(selected), 'seeds': per_seed,
            'unfinished': {g: sum(r[g + '_status'] != 'solved' for r in selected) for g in SOLVERS}}
    for left, right in [('rooms8', 'random'), ('rooms32', 'random'),
                        ('rooms128', 'random'), ('rooms128', 'rooms32')]:
        comparison = {}
        for solver in SOLVERS:
            matrix = []
            for seed in seeds:
                cells = []
                for room in rooms:
                    a, b = groups[left, seed, room], groups[right, seed, room]
                    if not a or not b:
                        raise ValueError('missing paired room')
                    cells.append(mean(r[solver] for r in a) - mean(r[solver] for r in b)
                                 if all(r[solver + '_status'] == 'solved' for r in a + b) else np.nan)
                matrix.append(cells)
            a = np.asarray(matrix)
            comparison[solver] = ({'difference': float(a.mean()), 'interval': interval(a),
                                   'seed_differences': a.mean(axis=1).tolist()}
                                  if np.isfinite(a).all() else {'withheld': 'unfinished searches'})
            matched_seeds, coverage = [], []
            for seed in seeds:
                cells = [matched(groups[left, seed, room], groups[right, seed, room], solver)
                         for room in rooms]
                weight = sum(n for _, n in cells)
                matched_seeds.append(sum(d for d, _ in cells) / weight if weight else None)
                coverage.append(weight)
            comparison[solver]['length_matched'] = {'seed_differences': matched_seeds,
                'pairs_per_seed': coverage, 'difference': mean(matched_seeds)
                if all(x is not None for x in matched_seeds) else None}
        result['comparisons'][left + '_minus_' + right] = comparison
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['Fresh room check', '',
             'Frozen A* generators. Six training seeds, 32 new rooms, 16 puzzles per room.',
             'All conditions use the same rooms and sampling draws. Higher means more search.',
             'Intervals resample seeds and rooms together. Six seeds still give limited precision.', '',
             'Condition | BFS mean | BFS sd across seeds | unique per 512 | already solved']
    for name, item in result['conditions'].items():
        values = item['seeds']
        bfs = [r['bfs'] for r in values]
        bfs_text = f'{mean(bfs):.1f} | {np.std(bfs, ddof=1):.1f}' if None not in bfs else 'withheld | withheld'
        lines.append(f"{name} | {bfs_text} | {mean(r['unique'] for r in values):.1f} | "
                     f"{100 * mean(r['solved_fraction'] for r in values):.1f}%")
    lines += ['', 'BFS comparisons. Positive favors the first condition.']
    for name, item in result['comparisons'].items():
        stat = item['bfs']
        if 'difference' in stat:
            lo, hi = stat['interval']
            wins = sum(v > 0 for v in stat['seed_differences'])
            lines.append(f"{name}: {stat['difference']:+.1f}, 95% interval [{lo:+.1f}, {hi:+.1f}], "
                         f"positive in {wins}/{len(seeds)} seeds.")
        else:
            lines.append(name + ': withheld due to unfinished searches.')
        m = stat['length_matched']
        matched_text = f"{m['difference']:+.1f}" if m['difference'] is not None else 'no overlap'
        lines.append(f"Same positive solution length within each room: {matched_text}, "
                     f"matched pairs by seed {m['pairs_per_seed']}.")
    lines += ['', 'Length matching is a descriptive check on overlapping lengths, not a causal effect.',
              'It drops solved boards, unfinished searches and lengths without overlap.',
              'The raw comparison remains the main result. All rows and statuses are saved.',
              'This checks room generalization, not mirror averaging or human puzzle difficulty.']
    (out / 'results.txt').write_text('\n'.join(lines) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('results/data_scaling'))
    parser.add_argument('--rooms-from', type=Path, help='reuse saved fresh rooms for exact reproduction')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rooms = (json.loads(args.rooms_from.read_text())['fresh'] if args.rooms_from
             else fresh_rooms(Path('results'), 32, 20261212))
    if len(rooms) != 32 or len({r['layout_id'] for r in rooms}) != 32:
        raise ValueError('expected 32 distinct evaluation rooms')
    (args.out / 'layouts.json').write_text(json.dumps({'fresh': rooms}, indent=2) + '\n')
    plan = {'layout_seed': 20261212, 'seeds': list(range(6)), 'rooms': 32, 'replicates': 16,
            'updates': 100, 'primary_comparison': 'rooms128 minus rooms32, mean BFS effort',
            'secondary': 'each learned model versus random; within room solution length matching',
            'stopping_rule': 'evaluate all six saved seeds once; no retraining or checkpoint selection',
            'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'python': sys.version, 'torch': torch.__version__, 'platform': platform.platform(),
            'checkpoints': {}}
    models = {}
    reference = None
    for seed in range(6):
        for size in (8, 32, 128):
            path = args.root / f'rooms{size}-seed{seed}' / 'generator_0100.pt'
            plan['checkpoints'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = torch.load(path, map_location='cpu', weights_only=True)
            cfg = saved['config']
            pools = json.loads((path.parent / 'layouts.json').read_text())
            known = {layout_key(parse_board(r['board'])) for split in pools.values() for r in split}
            if any(layout_key(parse_board(r['board'])) in known for r in rooms):
                raise ValueError('evaluation room overlaps a saved model split')
            design = tuple(cfg[k] for k in ('size', 'boxes', 'walls', 'steps', 'max_expansions', 'grader', 'arch', 'entropy_coef', 'episodes', 'epochs', 'minibatch'))
            if reference is None:
                reference = design
            if cfg['setting'] != 'single' or design != reference or saved['update'] != 100 or cfg['seed'] != seed or cfg['train_layouts'] != size:
                raise ValueError('checkpoints do not match the planned comparison')
            model = Generator(cfg['size'], cfg.get('arch', 'cnn'))
            model.load_state_dict(saved['model'])
            models[seed, f'rooms{size}'] = model.eval()
    (args.out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    started = time.perf_counter()
    rows = []
    for seed in range(6):
        seed_rows = []
        for item in rooms:
            rng = torch.Generator().manual_seed(10000000000 * (seed + 1) + item['seed'])
            noise = -torch.empty(cfg['steps'], 16, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
            start = parse_board(item['board'])
            for condition in CONDITIONS:
                model = models.get((seed, condition))
                for rep, board in enumerate(generate(model, start, noise)):
                    seed_rows.append({'seed': seed, 'layout': item['layout_id'], 'rep': rep,
                        'condition': condition, 'board': render(board), 'puzzle_key': puzzle_key(board),
                        **score(board, cfg['max_expansions'])})
        with (args.out / f'seed{seed}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(seed_rows)
        rows.extend(seed_rows)
        print(f'seed {seed} complete, {len(seed_rows)} puzzles, {time.perf_counter() - started:.1f}s', flush=True)
    summarize(rows, args.out)
    (args.out / 'runtime.json').write_text(json.dumps({'seconds': time.perf_counter() - started}, indent=2) + '\n')


if __name__ == '__main__':
    main()
