"""evaluate saved generators on fixed validation layouts across training."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from board import REVERSE_ACTIONS, layout_key, parse_board, puzzle_key
from evaluate_transfer import generate, score
from train import Generator

GRADERS = ('alternate_astar', 'fifo_astar', 'bfs')
UPDATES = [1, *range(10, 101, 10)]


def reward_score(row, setting):
    names = ('train_astar',) if setting == 'single' else ('train_astar', 'mirror_astar')
    # use the actual reward rule, including zero for incomplete scoring
    return mean(row[g] for g in names) if all(row[g + '_status'] == 'solved' for g in names) else 0.0


def summarize(rows, setting):
    result = {'count': len(rows), 'reward': mean(reward_score(r, setting) for r in rows),
              'incomplete_fraction': mean(any(r[g + '_status'] != 'solved' for g in GRADERS) for r in rows),
              'unique': len({r['puzzle_key'] for r in rows}),
              'already_solved_fraction': mean(r['shortest_moves'] == 0 for r in rows)}
    lengths = [r['shortest_moves'] for r in rows if r['shortest_moves'] is not None]
    result['mean_solution_length'] = mean(lengths) if lengths else None
    for g in GRADERS:
        completed = [r[g] for r in rows if r[g + '_status'] == 'solved']
        result[g] = mean(completed) if completed else None
        result[g + '_completed'] = len(completed)
    return result


def run(root, out, seeds=(0, 1, 2), replicates=16, split='valid'):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    summaries, reference = [], None
    for seed in seeds:
        score.cache_clear()
        with (out / f'scores-{seed}.csv').open('w', newline='') as file:
            writer = None
            for setting in ('single', 'mirror'):
                folder = root / f'{setting}-{seed}'
                pools = json.loads((folder / 'layouts.json').read_text())
                split_keys = [{layout_key(parse_board(x['board'])) for x in pools[s]} for s in ('train', 'valid', 'test')]
                assert not any(split_keys[a] & split_keys[b] for a, b in ((0, 1), (0, 2), (1, 2)))
                training = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
                for step in UPDATES:
                    saved = torch.load(folder / f'generator_{step:04d}.pt', map_location='cpu', weights_only=True)
                    cfg = saved['config']
                    if cfg.get('grader', 'astar') != 'astar':
                        raise ValueError('Use run_greedy.py for greedy-trained checkpoint evaluation')
                    assert (cfg['setting'], cfg['seed'], saved['update']) == (setting, seed, step)
                    design = (pools, cfg['steps'], cfg['max_expansions'], cfg['size'], cfg['boxes'], cfg['walls'])
                    if reference is None:
                        reference = design
                        (out / 'config.json').write_text(json.dumps(dict(root=str(root.resolve()), updates=UPDATES,
                            seeds=list(seeds), replicates=replicates, split=split, size=cfg['size'], boxes=cfg['boxes'],
                            walls=cfg['walls'], steps=cfg['steps'], cap=cfg['max_expansions']), indent=2) + '\n')
                    assert design == reference
                    model = Generator(cfg['size'])
                    model.load_state_dict(saved['model'])
                    rows = []
                    for item in pools[split]:
                        noise_seed = 10000000000 * (seed + 1) + item['seed']
                        rng = torch.Generator().manual_seed(noise_seed)
                        # same layouts and random draws at every checkpoint, for both methods
                        noise = -torch.empty(cfg['steps'], replicates, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
                        for rep, board in enumerate(generate(model.eval(), parse_board(item['board']), noise)):
                            row = dict(seed=seed, setting=setting, update=step, layout=item['layout_id'],
                                       rep=rep, noise_seed=noise_seed, puzzle_key=puzzle_key(board),
                                       **score(board, cfg['max_expansions']))
                            if writer is None:
                                writer = csv.DictWriter(file, fieldnames=row)
                                writer.writeheader()
                            writer.writerow(row)
                            rows.append(row)
                    window = [r for r in training if max(1, step - 9) <= r['update'] <= step]
                    stats = dict(seed=seed, setting=setting, update=step,
                                 training_reward=mean(r['mean_reward'] for r in window), **summarize(rows, setting))
                    summaries.append(stats)
                    file.flush()
                    (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
                    print(f'{setting} seed {seed}, update {step}: reward {stats["reward"]:.1f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'valid'), default='valid',
                        help='layouts to generate on; train measures fit to the training rooms')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    run(args.root, args.out, seeds=args.seeds, split=args.split)
