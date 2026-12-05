"""show how generated puzzles, their mirrors, rewards, and evals fit together."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from board import REVERSE_ACTIONS, mirror, parse_board, render
from evaluate_transfer import generate, score
from train import Generator


def example(root, seed, update):
    models, reference = {}, None
    for setting in ('single', 'mirror'):
        run = root / f'{setting}-{seed}'
        saved = torch.load(run / f'generator_{update:04d}.pt', map_location='cpu', weights_only=True)
        cfg = saved['config']
        pools = json.loads((run / 'layouts.json').read_text())
        design = (pools, cfg['steps'], cfg['max_expansions'], cfg['size'])
        if reference is None:
            reference = design
        assert design == reference
        model = Generator(cfg['size'])
        model.load_state_dict(saved['model'])
        models[setting] = model.eval()
    # first distinct pair needing at least two moves with a visible orientation effect
    for item in pools['train']:
        start = parse_board(item['board'])
        rng = torch.Generator().manual_seed(10000000000 * (seed + 1) + item['seed'])
        noise = -torch.empty(cfg['steps'], 16, len(REVERSE_ACTIONS)).exponential_(generator=rng).log()
        a = generate(models['single'], start, noise)
        b = generate(models['mirror'], start, noise)
        for rep, (left, right) in enumerate(zip(a, b)):
            if left.solved or right.solved or left == right:
                continue
            scores = [score(board, cfg['max_expansions']) for board in (left, right)]
            if any(s[k + '_status'] != 'solved' for s in scores for k in ('train_astar', 'mirror_astar')):
                continue
            if any(s['shortest_moves'] < 2 for s in scores):
                continue
            if all(s['train_astar'] == s['mirror_astar'] for s in scores):
                continue
            return {'seed': seed, 'update': update, 'layout': item['layout_id'], 'rep': rep,
                    'start': render(start), 'steps': cfg['steps'], 'split': 'train',
                    'selection': 'first distinct pair needing at least two moves with an orientation effect; illustrative only',
                    'A': {'board': render(left), 'mirror': render(mirror(left)), 'scores': scores[0]},
                    'B': {'board': render(right), 'mirror': render(mirror(right)), 'scores': scores[1]}}
    raise ValueError('no suitable pair; try another seed or checkpoint')


def draw_board(draw, x, y, board, cell=30):
    for r, line in enumerate(board.splitlines()):
        for c, tile in enumerate(line):
            a, b = x + c * cell, y + r * cell
            draw.rectangle((a, b, a + cell - 1, b + cell - 1),
                           fill='#475569' if tile == '#' else '#fffdf8', outline='#cbd5e1')
            if tile in '$*':
                draw.rounded_rectangle((a+4, b+4, a+cell-5, b+cell-5), radius=3, fill='#c78537')
            if tile in '@+':
                draw.ellipse((a+5, b+5, a+cell-6, b+cell-6), fill='#2563a5')
            if tile in '.*+':
                draw.ellipse((a+10, b+10, a+cell-11, b+cell-11), outline='#441d4b', width=3)


def draw_flow(data, output):
    img = Image.new('RGB', (1400, 1080), '#f8fafc')
    draw = ImageDraw.Draw(img)
    def text(x, y, value, size=24, color='#172033'):
        draw.text((x, y), value, font=ImageFont.load_default(size=size), fill=color)
    text(35, 20, 'Same CNN + PPO. Different reward calculation.', 36)
    text(35, 68, 'A and B make different puzzles. Each puzzle has its own left to right mirror.', 24)
    text(40, 140, '1. Start solved', 28)
    text(40, 185, 'Both generators get this same board.', 23)
    text(40, 220, 'Boxes are already on goals.', 23)
    draw_board(draw, 580, 112, data['start'], cell=24)
    text(830, 140, '2. Each CNN chooses backward moves', 25)
    text(830, 183, f"Up to {data['steps']} legal moves make a solvable puzzle.", 21)
    text(830, 218, 'They do not copy each other or flip each other.', 21)
    for x, letter, color in ((30, 'A', '#235b94'), (720, 'B', '#087e7e')):
        draw.rounded_rectangle((x, 320, x+650, 855), radius=16, fill='white', outline=color, width=3)
        text(x+24, 338, f"Generator {letter}: " + ('original score' if letter == 'A' else 'average of both scores'), 29, color)
        text(x+24, 385, '3. A* scores the generated puzzle', 22)
        group = data[letter]
        draw_board(draw, x+32, 465, group['board'])
        draw_board(draw, x+360, 465, group['mirror'])
        text(x+32, 427, f"{letter}'s generated puzzle", 23)
        text(x+360, 427, f"{letter}'s actual mirror", 23)
        draw.line((x+259, 562, x+338, 562), fill=color, width=3)
        draw.polygon([(x+338, 562), (x+326, 555), (x+326, 569)], fill=color)
        text(x+266, 580, 'flip', 20, color)
        original = group['scores']['train_astar']
        reflected = group['scores']['mirror_astar']
        text(x+32, 690, f'A* explores {original} positions', 22)
        text(x+360, 690, f'A* explores {reflected} positions', 22)
        if letter == 'A':
            text(x+32, 728, 'Used for reward', 21, color)
            text(x+360, 728, 'Shown only for comparison', 20)
            label = f'Reward = {original}'
            text(x+24, 785, label, 25, color)
            # Draw the arrow: the default font does not contain its Unicode glyph.
            end = x + 24 + draw.textlength(label, font=ImageFont.load_default(size=25))
            draw.line((end+14, 801, end+46, 801), fill=color, width=3)
            draw.polygon([(end+46, 801), (end+36, 795), (end+36, 807)], fill=color)
            text(end+58, 785, 'PPO updates CNN A', 25, color)
        else:
            text(x+32, 728, 'Both counts feed into the reward', 21, color)
            reward = (original + reflected) / 2
            text(x+24, 785, f'Reward = ({original} + {reflected}) / 2 = {reward:g}', 25, color)
            text(x+24, 818, 'PPO uses that reward to update CNN B', 21, color)
    text(35, 882, '4. EVALS: stop learning, then generate puzzles on new layouts', 28)
    text(35, 926, 'Other A* ordering + FIFO A* + BFS solve both models\' puzzles. Compare positions explored.', 24)
    text(35, 973, 'Blue circle = player     Gold square = box     Purple ring = goal', 21)
    text(35, 1014, f"Real generated examples: seed {data['seed']}, update {data['update']}, training layout, sample {data['rep']}.", 19)
    text(35, 1044, 'This illustrates the reward rule using saved policies. It is not a logged update or an overall result.', 19)
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    output.with_suffix('.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--update', type=int, default=100)
    parser.add_argument('--saved-example', action='store_true', help='redraw the existing JSON without resampling')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = (json.loads(args.output.with_suffix('.json').read_text()) if args.saved_example
            else example(args.root, args.seed, args.update))
    draw_flow(data, args.output)
