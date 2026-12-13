"""plot fresh room results with training seeds and paired uncertainty visible."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    data = json.loads((args.root / 'summary.json').read_text())
    names = ['random', 'rooms8', 'rooms32', 'rooms128']
    colors = ['#94a3b8', '#475569', '#2563eb', '#d97720']
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1, 1.25]})
    values = np.array([[r['bfs'] for r in data['conditions'][name]['seeds']] for name in names])
    for seed in range(values.shape[1]):
        axes[0].plot(range(4), values[:, seed], color='#cbd5e1', linewidth=1, zorder=1)
    for i, color in enumerate(colors):
        axes[0].scatter([i] * 6, values[i], color=color, s=35, zorder=2)
        axes[0].scatter(i, values[i].mean(), color=color, marker='_', s=600, linewidths=3, zorder=3)
    axes[0].set_xticks(range(4), ['Random', '8 rooms', '32 rooms', '128 rooms'])
    axes[0].set_ylabel('Mean BFS positions expanded')
    axes[0].set_title('Learning transfers, but room count is not monotonic', fontsize=12, loc='left', pad=18)
    axes[0].set_ylim(bottom=0)
    axes[0].grid(axis='y', alpha=.15)
    pairs = ['rooms8_minus_random', 'rooms32_minus_random', 'rooms128_minus_random', 'rooms128_minus_rooms32']
    labels = ['8 rooms vs random', '32 rooms vs random', '128 rooms vs random', '128 vs 32 rooms']
    for i, key in enumerate(pairs):
        stat = data['comparisons'][key]['bfs']
        x = stat['difference']
        low, high = stat['interval']
        axes[1].errorbar(x, i, xerr=[[x-low], [high-x]], fmt='o', color='#2563eb', capsize=4)
    axes[1].axvline(0, color='#64748b', linestyle=':', linewidth=1)
    axes[1].set_yticks(range(4), labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Paired difference in BFS effort (95% interval)')
    axes[1].set_title('More rooms than 32: promising, still uncertain', fontsize=12, loc='left', pad=18)
    axes[1].grid(axis='x', alpha=.15)
    fig.suptitle('Frozen generators on 32 fresh rooms', x=.07, ha='left', fontsize=17, weight='bold')
    fig.text(.07, .025, 'Six seeds. 16 puzzles per room. Left: dots are seeds, bars are means. Right: bootstrap over seeds and rooms.', fontsize=10, color='#475569')
    fig.tight_layout(rect=[0, .07, 1, .92], w_pad=3)
    for ext in ('png', 'pdf'):
        fig.savefig(args.root / f'fresh_rooms.{ext}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
