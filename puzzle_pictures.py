"""Four real puzzle examples from saved evaluations; no model training."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from board import mirror, parse_board, render, replay
from evaluate_ablation import new_rooms
from plot_mirror_stress import draw_board
from solve import solve


def read_pairs(path, conditions, ablation=False):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    pairs = {condition: {} for condition in conditions}
    rooms = {r['layout_id']: parse_board(r['board']) for r in new_rooms(32)[1]} if ablation else {}
    for row in rows:
        condition = row['condition']
        if condition not in pairs:
            continue
        if ablation:
            if row['update'] != '100' or row['status'] != 'solved' or row['already_solved'] == '1':
                continue
            # The CSV key merges mirrored copies. Restore the recorded room's
            # orientation before using its solver count; never guess if ambiguous.
            board = parse_board(row['key'])
            start = rooms[row['room']]
            candidates = [b for b in (board, mirror(board))
                          if (b.walls, b.goals) == (start.walls, start.goals)]
            if len(candidates) != 1:
                continue
            board = candidates[0]
            key = row['room'], int(row['draw'])
        else:
            if row['bfs_status'] != 'solved' or int(row['shortest_moves']) < 2:
                continue
            board = parse_board(row['board'])
            key = row['layout'], int(row['rep'])
        pairs[condition][key] = dict(source=str(path), source_row=row,
                                     board=render(board), bfs=int(row['bfs']))
    return pairs


def choose_pair(groups, conditions):
    left, right = [groups[c] for c in conditions]
    medians = [median(r['bfs'] for r in group.values()) for group in (left, right)]
    shared = [key for key in left.keys() & right.keys() if left[key]['board'] != right[key]['board']]
    if not shared:
        raise ValueError('no distinct matched nontrivial examples')
    # Closest to each group's median, not the largest improvement. Ties use the
    # room id and draw index, so selection is reproducible across machines.
    def distance(key):
        return sum(abs(group[key]['bfs'] - middle) / max(1, middle)
                   for group, middle in zip((left, right), medians))
    key = min(shared, key=lambda k: (distance(k), k))
    selected = [left[key].copy(), right[key].copy()]
    boards = [parse_board(item['board']) for item in selected]
    assert (boards[0].walls, boards[0].goals) == (boards[1].walls, boards[1].goals)
    for item, board in zip(selected, boards):
        bfs = solve(board, method='bfs', order='URDL', max_expansions=10000)
        astar = solve(board, max_expansions=10000)
        if bfs.status != 'solved' or astar.status != 'solved':
            raise ValueError('selected example did not solve')
        if bfs.expanded != item['bfs']:
            raise ValueError('displayed board does not reproduce its recorded BFS count')
        assert len(bfs.solution) == len(astar.solution)
        assert replay(board, bfs.solution).solved
        item.update(shortest_moves=len(bfs.solution), solution=bfs.solution)
    return dict(room=key[0], draw=key[1], group_medians=medians,
                selection='matched room/draw closest to the two group medians; distinct nontrivial boards; seed 0',
                examples=selected)


def draw_pair(axes, pair, labels):
    for ax, example, label in zip(axes, pair['examples'], labels):
        draw_board(ax, parse_board(example['board']), label)
        ax.text(.5, -.07,
                f"{example['shortest_moves']} moves to solve  |  BFS searched {example['bfs']} states",
                transform=ax.transAxes, ha='center', fontsize=12, color='#334155')


def save(fig, out, name):
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'{name}.{extension}', dpi=200, facecolor='white')
    plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    first = choose_pair(read_pairs(Path('results/paired/validation-0.csv'), ('random', 'single_100')),
                        ('random', 'single_100'))
    second = choose_pair(read_pairs(Path('results/ablation/eval-0.csv'), ('0.01', '0.1'), ablation=True),
                         ('0.01', '0.1'))
    first.update(title='Random moves versus a trained generator',
                 labels=['Random legal reverse moves', 'Trained generator A'],
                 context='Original A* experiment | A: CNN + PPO, 100 updates | same starting room and sampling draws')
    second.update(title='Changing the entropy bonus', labels=['Entropy bonus 0.01', 'Entropy bonus 0.1'],
                  context='Both: CNN + PPO, mirror reward, 100 updates | same starting room and sampling draws')
    data = dict(seed=0, pairs=[first, second],
                note='Illustrative matched examples, not evidence that one method wins. No retraining or new experiment scores.',
                symbols='Blue circle: player. Orange square: box. Green dot: goal; a dot on a box means it is on a goal.')
    (out / 'examples.json').write_text(json.dumps(data, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12})
    for pair, name in zip(data['pairs'], ('random_vs_trained', 'entropy_comparison')):
        fig, axes = plt.subplots(1, 2, figsize=(10, 6.7))
        fig.subplots_adjust(left=.08, right=.92, bottom=.24, top=.73, wspace=.25)
        fig.suptitle(pair['title'], fontsize=23, y=.96)
        fig.text(.5, .88, pair['context'], ha='center', fontsize=10, color='#475569')
        draw_pair(axes, pair, pair['labels'])
        fig.text(.08, .10, 'Blue circle = player     Orange square = box     Green dot = goal', fontsize=11)
        fig.text(.08, .055, 'Real saved outputs, seed 0. Chosen near typical search counts; compare aggregate results separately.',
                 fontsize=10, color='#475569')
        save(fig, out, name)
    fig, axes = plt.subplots(2, 2, figsize=(10, 11.6))
    fig.subplots_adjust(left=.08, right=.92, bottom=.12, top=.84, hspace=.5, wspace=.3)
    fig.suptitle('What the generators actually produce', fontsize=25, y=.97)
    fig.text(.5, .92, 'Same starting room within each row. Blue = player; orange = box; green = goal.',
             ha='center', fontsize=11, color='#475569')
    for row, pair in zip(axes, data['pairs']):
        draw_pair(row, pair, pair['labels'])
    fig.text(.08, .055, 'Top: original A* experiment. Bottom: mirror-reward entropy ablation. All trained models: update 100.\n'
             'Seed 0 examples selected near median search counts. These four boards do not show the overall winner.',
             fontsize=10, color='#475569', linespacing=1.6)
    save(fig, out, 'overview')
    notes = ['Puzzle picture assets', '', data['note'], data['symbols'], '',
             'The top comparison uses existing validation rows for random generation and A at update 100.',
             'The entropy comparison uses existing ablation evaluation rows, which are on separate held-out rooms.',
             'The two rows are separate comparisons; do not compare top-to-bottom as a controlled change.',
             'The ablation CSV stores mirror-canonical boards. We restore the room orientation using walls/goals,',
             'then verify the displayed board reproduces the saved BFS count. Ambiguous orientations are skipped.',
             'All four solutions were replayed; A* and BFS agree on optimal move length.', '',
             'Selection: fixed seed 0 and update 100; distinct nontrivial boards from a shared room and draw.',
             'Choose the pair minimizing summed relative distance to the groups\' median BFS counts.',
             'Original comparison excludes fewer than two solution moves; ablation excludes already-solved outputs.',
             'No rule requires the trained or higher-entropy example to look harder or win.', '',
             'Use aggregate tables for claims about diversity or difficulty. Individual pictures illustrate board changes.',
             'Talking points: shortest solution length and search effort are different measurements.',
             'A larger entropy bonus encourages more random action choices; it does not guarantee each sampled puzzle is harder.',
             'Variety is a property of many generated boards, so use the ablation diversity plot for that claim.',
             'The original A* results do not prove cheating occurred. The greedy study shows a real orientation effect,',
             'but mirror averaging did not consistently improve transfer across its three training seeds.', '',
             'Reproduce: python puzzle_pictures.py',
             'Redraw the corrected reward diagram: python plot_transfer.py results/paired figures/reward-flow.png --saved-example']
    (out / 'README.txt').write_text('\n'.join(notes) + '\n')
    for pair in data['pairs']:
        print(pair['title'], 'room', pair['room'], 'draw', pair['draw'])
        for label, item in zip(pair['labels'], pair['examples']):
            print(f"  {label}: {item['shortest_moves']} optimal moves, {item['bfs']} BFS states")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('figures/puzzle_examples'))
    args = parser.parse_args()
    main(args.out)
