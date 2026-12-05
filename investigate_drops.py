"""check what changed alongside the late score drops, using saved puzzles."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from compare_lengths import compare


def diagnostics(rows):
    known = [r for r in rows if r['shortest_moves'] != '']
    positive = [r for r in known if int(r['shortest_moves']) > 0]
    completed = [r for r in positive if r['bfs_status'] == 'solved']
    unique = {}
    for row in completed:
        unique.setdefault(row['puzzle_key'], row) # keep the first completed sample of each configuration
    avg = lambda values: mean(values) if values else None
    return dict(count=len(rows), known_lengths=len(known),
                bfs_incomplete=sum(r['bfs_status'] != 'solved' for r in rows),
                mean_length=avg([int(r['shortest_moves']) for r in known]),
                unique=len({r['puzzle_key'] for r in rows}),
                solved_start_pct=100 * sum(int(r['shortest_moves']) == 0 for r in known) / len(rows),
                positive_count=len(positive), positive_bfs_completed=len(completed),
                positive_bfs_mean=avg([int(r['bfs']) for r in completed]),
                unique_positive_bfs_completed=len(unique),
                unique_positive_bfs_mean=avg([int(r['bfs']) for r in unique.values()]))


def investigate(folder, before, after):
    raw = []
    for seed in (0, 1, 2):
        with (folder / f'scores-{seed}.csv').open() as f:
            raw.extend(csv.DictReader(f))
    output = {}
    for setting in ('single', 'mirror'):
        case = {'before_update': before, 'after_update': after, 'seeds': {}, 'matched': {}}
        for seed in (0, 1, 2):
            case['seeds'][str(seed)] = {label: diagnostics([r for r in raw if r['setting'] == setting
                and int(r['seed']) == seed and int(r['update']) == step])
                for label, step in [('before', before), ('after', after)]}
        # reuse the same matching rule, with before and after as the two groups
        mapped = [dict(r, condition='single_100' if int(r['update']) == before else 'mirror_100')
                  for r in raw if r['setting'] == setting and int(r['update']) in (before, after)]
        for name, minimum, layout in [('length', 5, False), ('layout_length', 2, True)]:
            report, _ = compare(mapped, min_count=minimum, by_layout=layout)
            case['matched'][name] = {}
            for seed, stats in report['seeds'].items():
                bfs = stats['solvers']['bfs']
                case['matched'][name][seed] = dict(before=bfs['a'], after=bfs['b'],
                    percent_change=bfs['b_percent_change'], before_retained=stats['retained_a'],
                    after_retained=stats['retained_b'], strata=stats['strata'])
        output[setting] = case
    return output


def plot(inputs, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True)
    colors = {'single': '#2367ad', 'mirror': '#d05c19'}
    metrics = [('mean_solution_length', 'Shortest solution length', 'Mean moves'),
               ('unique', 'Different puzzles generated', 'Unique configurations out of 512'),
               ('already_solved_fraction', 'Already solved at generation', '% needing zero moves')]
    for row_idx, (size, folder, before) in enumerate(inputs):
        rows = json.loads((folder / 'summary.json').read_text())
        for col, (metric, title, ylabel) in enumerate(metrics):
            ax = axes[row_idx, col]
            ax.axvspan(before, 100, color='#888888', alpha=0.10)
            for setting in ('single', 'mirror'):
                series = []
                for seed in (0, 1, 2):
                    selected = sorted([r for r in rows if r['setting'] == setting and r['seed'] == seed], key=lambda r:r['update'])
                    updates = [r['update'] for r in selected]
                    values = [r[metric] * (100 if col == 2 else 1) for r in selected]
                    series.append(values)
                    ax.plot(updates, values, color=colors[setting], alpha=0.22, linewidth=1)
                ax.plot(updates, [mean(v) for v in zip(*series)], color=colors[setting], linewidth=2.6, marker='o', markersize=3)
            ax.set_title(f'{size}×{size}: {title}', fontsize=11)
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            if col == 1:
                ax.set_ylim(0,512)
            ax.set_xticks([1,20,40,60,80,100])
            ax.grid(alpha=0.14)
            ax.spines[['top','right']].set_visible(False)
            if row_idx == 1:
                ax.set_xlabel('PPO training update')
    fig.suptitle('What changes when the scores drop?', fontsize=18, y=0.98)
    fig.legend(handles=[Line2D([0],[0],color=colors[s],lw=3,label=label) for s,label in
                        [('single','A: original reward'),('mirror','B: mirror average')]],
               loc='upper center',bbox_to_anchor=(0.5,0.94),ncol=2,frameon=False)
    fig.text(0.5,0.025,'Bold: mean of 3 seeds. Faint: individual seeds. Gray: the previously discussed drop windows.\n'
             '512 validation samples per seed and checkpoint. Mirrored copies count as one configuration.\n'
             'Length includes solved starts and excludes unknown lengths. These are associations, not proven causes.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,0.12,1,0.88],h_pad=2)
    for extension in ('png','pdf'):
        fig.savefig(out/f'drop-diagnostics.{extension}',dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--small',type=Path,default=Path('results/curves_7x7'))
    parser.add_argument('--large',type=Path,default=Path('results/curves_8x8'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    inputs = [(7,args.small,80),(8,args.large,50)]
    (args.out/'config.json').write_text(json.dumps(dict(small=str(args.small), large=str(args.large),
        small_window=[80,100], large_window=[50,100], seeds=[0,1,2],
        note='windows chosen from the previously reported curves; exploratory analysis'),indent=2)+'\n')
    reports = {str(size):investigate(folder,before,100) for size,folder,before in inputs}
    (args.out/'summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    plot(inputs,args.out)
    print(args.out)
