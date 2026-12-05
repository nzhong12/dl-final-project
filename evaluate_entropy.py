"""evaluate the mirror generator's entropy bonus on matched 7x7 rooms."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import torch

from board import REVERSE_ACTIONS, parse_board, puzzle_key
from evaluate_transfer import generate
from pilot import make_pools
from solve import solve
from train import Generator


@lru_cache(maxsize=4096)
def search(board):
    return solve(board, method='bfs', order='URDL', max_expansions=10000)


def evaluate(root, seed):
    torch.set_num_threads(1)
    reference = make_pools(7, 32, 7, 2, 4)
    used = {room['layout_id'] for rooms in reference.values() for room in rooms}
    candidates = make_pools(65537, 64, 7, 2, 4)['test']
    rooms = [room for room in candidates if room['layout_id'] not in used][:32]
    assert len(rooms) == 32
    path = root / f'eval-{seed}.csv'
    if path.exists():
        raise FileExistsError(path)
    with path.with_suffix('.tmp').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed','entropy','update','room','draw','key','already_solved','bfs','status'])
        ref_cfg = None
        for weight in ('0','0.01','0.03'):
            run = root / f'{weight}-seed{seed}'
            assert json.loads((run / 'layouts.json').read_text()) == reference
            for update in (80,100):
                ckpt = torch.load(run / f'generator_{update:04d}.pt', weights_only=True)
                cfg = dict(ckpt['config'])
                assert cfg['setting'] == 'mirror' and cfg['seed'] == seed and ckpt['update'] == update
                assert cfg.pop('entropy_coef') == float(weight)
                cfg.pop('out')
                if ref_cfg is None:
                    ref_cfg = cfg
                assert cfg == ref_cfg
                model = Generator(cfg['size'])
                model.load_state_dict(ckpt['model'])
                model.eval()
                for room in rooms:
                    start = parse_board(room['board'])
                    rng = torch.Generator().manual_seed(10000000000 + room['seed'])
                    noise = -torch.empty(cfg['steps'],16,len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
                    for i,board in enumerate(generate(model,start,noise)):
                        result = search(board)
                        writer.writerow([seed,weight,update,room['layout_id'],i,puzzle_key(board),
                                         int(board.solved),result.expanded,result.status])
            f.flush()
    path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    args = parser.parse_args()
    evaluate(args.root,args.seed)
