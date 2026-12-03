from dataclasses import dataclass, replace


DIRECTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L"}
REVERSE_ACTIONS = tuple("walk_" + d for d in DIRECTIONS) + tuple("pull_" + d for d in DIRECTIONS)


@dataclass(frozen=True)
class Board:
    width: int
    height: int
    walls: frozenset[int]
    goals: frozenset[int]
    boxes: frozenset[int]
    player: int

    @property
    def solved(self):
        return self.boxes == self.goals

    @property
    def state(self):
        return self.player, self.boxes


def neighbor(board, pos, direction):
    dr, dc = DIRECTIONS[direction]
    row, col = divmod(pos, board.width)
    row, col = row + dr, col + dc
    if not (0 <= row < board.height and 0 <= col < board.width):
        return None
    return row * board.width + col


def parse_board(text):
    rows = text.strip("\n").splitlines()
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("board needs nonempty rows with the same width")
    walls, goals, boxes, players = set(), set(), set(), []
    for row, line in enumerate(rows):
        for col, tile in enumerate(line):
            pos = row * len(line) + col
            if tile not in "# .$@*+":
                raise ValueError(f"unknown tile: {tile!r}")
            if tile == "#":
                walls.add(pos)
            if tile in ".*+":
                goals.add(pos)
            if tile in "$*":
                boxes.add(pos)
            if tile in "@+":
                players.append(pos)
    if len(players) != 1 or not boxes or len(boxes) != len(goals):
        raise ValueError("need one player and an equal, nonzero number of boxes and goals")
    return Board(len(rows[0]), len(rows), frozenset(walls), frozenset(goals), frozenset(boxes), players[0])


def render(board):
    tiles = []
    for pos in range(board.width * board.height):
        tile = "#" if pos in board.walls else "." if pos in board.goals else " "
        if pos in board.boxes:
            tile = "*" if pos in board.goals else "$"
        if pos == board.player:
            tile = "+" if pos in board.goals else "@"
        tiles.append(tile)
    return "\n".join("".join(tiles[i:i + board.width]) for i in range(0, len(tiles), board.width))


def forward_move(board, direction):
    dest = neighbor(board, board.player, direction)
    if dest is None or dest in board.walls:
        return None
    boxes = board.boxes
    if dest in boxes: # normal moves can only push
        beyond = neighbor(board, dest, direction)
        if beyond is None or beyond in board.walls or beyond in boxes:
            return None
        boxes = (boxes - {dest}) | {beyond}
    return replace(board, player=dest, boxes=frozenset(boxes))


def reverse_move(board, action):
    if action not in REVERSE_ACTIONS:
        raise ValueError(f"unknown reverse action: {action}")
    kind, direction = action.split("_")
    dest = neighbor(board, board.player, direction)
    if dest is None or dest in board.walls or dest in board.boxes:
        return None
    boxes = board.boxes
    if kind == "pull":
        # the box behind us moves into our old square
        behind = neighbor(board, board.player, OPPOSITE[direction])
        if behind not in boxes:
            return None
        boxes = (boxes - {behind}) | {board.player}
    return replace(board, player=dest, boxes=frozenset(boxes))


def legal_reverse_actions(board):
    return [action for action in REVERSE_ACTIONS if reverse_move(board, action) is not None]


def replay(board, moves):
    for direction in moves:
        next_board = forward_move(board, direction)
        if next_board is None:
            raise ValueError(f"illegal solution move: {direction}")
        board = next_board
    return board


def mirror(board):
    def flip(pos):
        row, col = divmod(pos, board.width)
        return row * board.width + board.width - 1 - col
    return Board(board.width, board.height, frozenset(map(flip, board.walls)),
                 frozenset(map(flip, board.goals)), frozenset(map(flip, board.boxes)), flip(board.player))


def mirror_moves(moves):
    # horizontal reflection only swaps left and right
    return moves.translate(str.maketrans("LR", "RL"))


def puzzle_key(board):
    return min(render(board), render(mirror(board))) # merge mirrored copies


def layout_key(board):
    # keep rotated and mirrored layouts in the same split
    rows = ["".join("#" if r * board.width + c in board.walls else " "
                    for c in range(board.width)) for r in range(board.height)]
    variants = []
    for _ in range(4):
        variants.extend(["\n".join(rows), "\n".join(row[::-1] for row in rows)])
        rows = ["".join(col) for col in zip(*rows[::-1])]
    return min(variants)


def encode(board):
    # four channels: walls, goals, boxes, player
    channels = []
    for cells in [board.walls, board.goals, board.boxes, {board.player}]:
        channels.append([[float(row * board.width + col in cells)
                          for col in range(board.width)] for row in range(board.height)])
    return channels
