"""draw two matched pairs of held-out puzzles from the transfer experiment."""
import argparse
import csv
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont


def examples(root):
    pairs = {}
    for path in sorted(root.glob("heldout-*.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                key = int(row["seed"]), row["layout"], int(row["rep"])
                pairs.setdefault(key, {})[row["condition"]] = row

    # take a middle-sized difference in each direction, keeping both puzzles unsolved at the start
    for sign in (1, -1):
        candidates = []
        for key, pair in pairs.items():
            single, mirror = pair["single_100"], pair["mirror_100"]
            if min(int(r["shortest_moves"]) for r in (single, mirror)) == 0:
                continue
            gap = sign * (int(single["bfs"]) - int(mirror["bfs"]))
            if gap > 0:
                candidates.append((gap, key, single, mirror))
        middle = median(row[0] for row in candidates)
        yield min(candidates, key=lambda row: (abs(row[0] - middle), row[1]))


def draw_board(draw, x, y, board):
    cell = 31
    for r, line in enumerate(board.splitlines()):
        for c, tile in enumerate(line):
            a, b = x + c * cell, y + r * cell
            color = "#475569" if tile == "#" else "#fffdf8"
            draw.rectangle((a, b, a+30, b+30), fill=color, outline="#cbd5e1")
            if tile in "$*":
                draw.rounded_rectangle((a+4,b+4,a+26,b+26), radius=3, fill="#c78537")
            if tile in "@+":
                draw.ellipse((a+5,b+5,a+25,b+25), fill="#2563a5")
            if tile in ".*+":
                draw.ellipse((a+10,b+10,a+20,b+20), outline="#441d4b", width=3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    img = Image.new("RGB", (950,825), "#fafaf8")
    draw = ImageDraw.Draw(img)
    def label(x,y,s,size):
        draw.text((x,y),s,fill="#202a35",font=ImageFont.load_default(size=size))
    label(35,20,"What did each generator build?",36)
    label(35,72,"Each row uses the same starting board and action noise for both policies.",22)
    label(335,125,"Single reward",26)
    label(650,125,"Mirror reward",26)
    for i, (_, key, a, b) in enumerate(examples(args.root)):
        y = 175 + i*292
        label(35,y+63,"Single took more" if i == 0 else "Mirror took more",25)
        label(35,y+97,"BFS expansions",22)
        label(35,y+146,f"Seed {key[0]}, rollout {key[2]}",17)
        for x, row in [(335,a), (650,b)]:
            draw_board(draw,x,y,row["board"])
            label(x,y+225,f'BFS expansions: {row["bfs"]}',21)
            label(x,y+253,f'Optimal moves: {row["shortest_moves"]}',18)
    label(35,773,"Blue circle = player     Gold square = box     Purple ring = goal",20)
    img.save(args.output)


if __name__ == "__main__":
    main()
