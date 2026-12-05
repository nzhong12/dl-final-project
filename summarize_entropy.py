"""summarize the three-seed entropy ablation and plot every training seed."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(root, out):
    groups = defaultdict(list)
    paired_ids = None
    for seed in range(3):
        with (root / f'eval-{seed}.csv').open() as f:
            for row in csv.DictReader(f):
                assert int(row['seed']) == seed
                groups[row['entropy'],int(row['update']),seed].append(row)
    fields = ['unique','solved_start_pct','bfs_mean','bfs_median','bfs_caps']
    metrics = {}
    weights = ('0','0.01','0.03')
    out.mkdir(parents=True,exist_ok=True)
    with (out / 'per-seed.csv').open('w',newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['entropy','update','seed',*fields])
        for w in weights:
            for step in (80,100):
                for seed in range(3):
                    rows = groups[w,step,seed]
                    ids = {(r['room'],r['draw']) for r in rows}
                    if paired_ids is None:
                        paired_ids = ids
                    assert ids == paired_ids and len(ids) == len(rows) == 512
                    assert all(r['status'] in ('solved','node_limit') for r in rows)
                    bfs = [int(r['bfs']) for r in rows]
                    values = [len({r['key'] for r in rows}),100*mean(int(r['already_solved']) for r in rows),
                              mean(bfs),median(bfs),sum(r['status'] != 'solved' for r in rows)]
                    metrics[w,step,seed] = dict(zip(fields,values))
                    writer.writerow([w,step,seed,*values])
    def series(w,step,field):
        return [metrics[w,step,s][field] for s in range(3)]
    lines = ['# Does a stronger PPO entropy bonus preserve puzzle diversity?', '',
             'The primary outcome is distinct puzzles per 512 samples at update 100. Horizontal mirrors count as duplicates. The secondary outcomes are already-solved starts, BFS search effort, and change in diversity from updates 80 to 100.', '',
             '| Entropy bonus | Unique at 80 | Unique at 100 | Already solved at 100 | Mean BFS at 100 | BFS caps at 100 |',
             '|---|---:|---:|---:|---:|---:|']
    for w in weights:
        row = [mean(series(w,80,'unique')),mean(series(w,100,'unique')),
               mean(series(w,100,'solved_start_pct')),mean(series(w,100,'bfs_mean')),
               sum(series(w,100,'bfs_caps'))]
        lines.append(f'| {w} | {row[0]:.1f} | {row[1]:.1f} | {row[2]:.1f}% | {row[3]:.1f} | {row[4]} |')
    lines += ['', 'Cells are seed means except for caps, which are summed. BFS includes solved starts and repeats, and counts capped searches at their 10,000-expansion limit.', '',
              '## Matched changes from the default at update 100','']
    for w in ('0','0.03'):
        for field in ('unique','bfs_mean'):
            deltas = [x-y for x,y in zip(series(w,100,field),series('0.01',100,field))]
            lines.append(f'- {w} minus 0.01, {field}, by seed (0, 1, 2): '+', '.join(f'{x:+.1f}' for x in deltas)+'.')
    lines += ['', '## Reproduction','',
              'All nine models were trained from scratch on the CPU with identical initialization within each seed, the original 32 training rooms, 100 updates, 32 episodes per update, 60 reverse moves, and the mirror reward. Each checkpoint was frozen and evaluated on the same 32 new room geometries and the same 16 draws per room. These rooms exclude every geometry in the original 7×7 train, validation, and test splits. Room sampler seed 65537. The number of independent training replicas is three per coefficient.', '',
              'From the repository root, with PyTorch and Matplotlib installed, choose a new results directory and run:', '', '```sh',
              'for seed in 0 1 2; do', '  for weight in 0 0.01 0.03; do',
              '    python train.py --setting mirror --seed "$seed" --entropy-coef "$weight" --layouts 32 --updates 100 --out "results/entropy-repeat/${weight}-seed${seed}"',
              '  done', '  python evaluate_entropy.py results/entropy-repeat --seed "$seed"', 'done',
              'python summarize_entropy.py results/entropy-repeat results/entropy-repeat/report', '```']
    (out / 'results.md').write_text('\n'.join(lines)+'\n')
    fig,axes = plt.subplots(1,2,figsize=(8.4,3.6))
    for ax,field,title in zip(axes,('unique','bfs_mean'),('Distinct puzzles per 512','Mean BFS expansions')):
        for s in range(3):
            ax.plot(weights,[metrics[w,100,s][field] for w in weights],marker='o',label=f'Seed {s}')
        ax.set_title(title)
        ax.set_xlabel('Entropy bonus')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Mirror generator after 100 PPO updates')
    fig.tight_layout()
    fig.savefig(out / 'entropy-by-seed.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    options = parser.parse_args()
    summarize(options.root,options.out)
