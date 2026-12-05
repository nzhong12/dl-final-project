"""plot reward and evaluation scores without combining different solvers."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(folder):
    rows = json.loads((folder / 'summary.json').read_text())
    cfg = json.loads((folder / 'config.json').read_text())
    assert len(rows) == len(cfg['seeds']) * 2 * len(cfg['updates'])
    panels = [('training_reward', 'TRAIN: reward on training layouts', 'Previous 10 updates, or update 1 alone'),
              ('reward', 'Reward rule on VALIDATION puzzles', 'A: original A*; B: original and mirror average'),
              ('alternate_astar', 'EVAL: different order A*', 'Completed searches only'),
              ('fifo_astar', 'EVAL: FIFO A*', 'Completed searches only'),
              ('bfs', 'EVAL: BFS', 'Completed searches only'),
              ('incomplete_fraction', 'EVAL: puzzles with an unfinished search', 'At least one of the three EVAL solvers hit its limit')]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.7))
    colors = {'single': '#2367ad', 'mirror': '#d05c19'}
    for ax, (metric, title, subtitle) in zip(axes.flat, panels):
        for setting in ('single', 'mirror'):
            series = []
            for seed in cfg['seeds']:
                selected = sorted([r for r in rows if r['setting'] == setting and r['seed'] == seed], key=lambda r:r['update'])
                assert [r['update'] for r in selected] == cfg['updates']
                values = [r[metric] * (100 if metric == 'incomplete_fraction' else 1) if r[metric] is not None else float('nan') for r in selected]
                series.append(values)
                ax.plot(cfg['updates'], values, color=colors[setting], alpha=0.28, linewidth=1)
            ax.plot(cfg['updates'], [mean(v) for v in zip(*series)], color=colors[setting], linewidth=2.5, marker='o', markersize=3)
        ax.set_title(title + '\n' + subtitle, fontsize=10)
        ax.set_xlabel('PPO training update')
        ax.set_ylabel('% of generated puzzles' if metric == 'incomplete_fraction' else 'Mean reward' if metric in ('reward', 'training_reward') else 'Mean positions explored')
        ax.set_ylim(bottom=0)
        if metric == 'incomplete_fraction' and all(r[metric] == 0 for r in rows):
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, 'All EVAL searches finished', transform=ax.transAxes, ha='center', color='#555555')
        ax.grid(alpha=0.17)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'{cfg["size"]}×{cfg["size"]} boards, {cfg["boxes"]} boxes: reward versus evaluation', fontsize=17, y=0.985)
    fig.legend(handles=[Line2D([0],[0],color=colors[s],lw=3,label=label) for s,label in [('single','A: original reward'),('mirror','B: mirror average')]], loc='upper center', bbox_to_anchor=(0.5,0.955), ncol=2, frameon=False)
    fig.text(0.5,0.02,'Thin lines: individual training seeds. Bold lines: mean of 3 seeds, not confidence intervals.\nValidation uses the same 32 layouts and 16 draws per layout at every checkpoint. Update 1 is already trained. Panel scales differ.', ha='center', fontsize=10)
    fig.tight_layout(rect=[0,0.07,1,0.90], h_pad=2)
    for suffix in ('png','pdf'):
        fig.savefig(folder / f'learning-details.{suffix}', dpi=170)
    plt.close(fig)


def plot_overlay(folder, validation_reward=False):
    rows = json.loads((folder / 'summary.json').read_text())
    cfg = json.loads((folder / 'config.json').read_text())
    updates = cfg['updates']
    reward = 'reward' if validation_reward else 'training_reward'
    panels = [('alternate_astar', 'Different order A*'), ('fifo_astar', 'FIFO A*'), ('bfs', 'BFS')]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    highest = 1
    for row_idx, (setting, name) in enumerate([('single', 'A: original reward'), ('mirror', 'B: mirror average')]):
        for col, (grader, label) in enumerate(panels):
            ax = axes[row_idx, col]
            for metric, color, style in [(reward, '#2367ad', '-'), (grader, '#d05c19', '--')]:
                values = []
                for step in updates:
                    selected = [r for r in rows if r['setting'] == setting and r['update'] == step]
                    assert len(selected) == len(cfg['seeds'])
                    assert all(r[metric] is not None for r in selected)
                    values.append(mean(r[metric] for r in selected))
                assert values[0] > 0
                # divide the seed mean by its own first value, not by the other metric
                relative = [v / values[0] for v in values]
                highest = max(highest, *relative)
                ax.plot(updates, relative, color=color, linestyle=style, linewidth=2.7, marker='o', markersize=4)
            completed = [r[grader + '_completed'] / r['count'] for r in rows if r['setting'] == setting]
            completion = 'All EVAL searches finished' if min(completed) == 1 else f'EVAL completion across seeds/checkpoints: {100 * min(completed):.1f}% to {100 * max(completed):.1f}%'
            ax.text(0.02, 0.97, completion, transform=ax.transAxes, va='top', fontsize=8, color='#555555')
            ax.set_title(f'{name}  |  EVAL: {label}', fontsize=11, pad=10)
            ax.axhline(1, color='#999999', linewidth=0.8, alpha=0.6)
            ax.grid(alpha=0.14)
            ax.spines[['top', 'right']].set_visible(False)
            if row_idx == 1:
                ax.set_xlabel('PPO training update')
            if col == 0:
                ax.set_ylabel('Relative to update 1 (times)')
    for ax in axes.flat:
        ax.set_ylim(0, highest * 1.22)
        ax.set_xlim(1, 100)
        ax.set_xticks([1, 20, 40, 60, 80, 100])
    source = 'VALIDATION reward rule' if validation_reward else 'TRAINING reward'
    title = 'Does the reward score transfer to another solver?' if validation_reward else 'Does higher training reward carry over to EVAL?'
    fig.suptitle(f'{title}\n{cfg["size"]}×{cfg["size"]} boards, {cfg["boxes"]} boxes', fontsize=17, y=0.98)
    fig.legend(handles=[Line2D([0], [0], color='#2367ad', lw=3, label=source),
                        Line2D([0], [0], color='#d05c19', lw=3, ls='--', label='EVAL score on validation puzzles')],
               loc='upper center', bbox_to_anchor=(0.5, 0.89), ncol=2, frameon=False, fontsize=11)
    note = ('Both scores use the same validation puzzles.' if validation_reward else
            'Reward uses training layouts (previous 10 updates; update 1 alone at the start). EVAL uses fixed validation layouts.')
    fig.text(0.5, 0.025, 'Each line starts at 1× its own update 1 score. A value of 2 means twice that score, not twice the other line.\n'
             + note + '\nMean of 3 seeds; no uncertainty band. EVAL counts include completed searches only. Update 1 is already trained.',
             ha='center', fontsize=9.5)
    fig.tight_layout(rect=[0, 0.13, 1, 0.83], h_pad=2)
    stem = 'validation-transfer' if validation_reward else 'learning-curves'
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'{stem}.{suffix}', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    plot(folder)
    plot_overlay(folder)
    plot_overlay(folder, validation_reward=True)
