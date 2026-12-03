import random
from dataclasses import dataclass

from board import Board, DIRECTIONS, OPPOSITE, legal_reverse_actions, neighbor, replay, reverse_move


@dataclass
class Puzzle:
    board: Board
    start: Board
    reverse_actions: list[str]
    solution: str

    @property
    def pulls(self):
        return sum(action.startswith("pull_") for action in self.reverse_actions)


def make_solved_board(seed, size=7, boxes=2, inner_walls=4):
    if size < 5 or boxes < 1 or boxes > 4 or inner_walls < 0:
        raise ValueError("use size >= 5, 1 to 4 boxes, and nonnegative inner_walls")
    inside = [r * size + c for r in range(1, size - 1) for c in range(1, size - 1)]
    if len(inside) - inner_walls < boxes + 2:
        raise ValueError("not enough floor space")
    rng = random.Random(seed)
    border = {r * size + c for r in range(size) for c in range(size)
              if r in (0, size - 1) or c in (0, size - 1)}
    for _ in range(1000):
        walls = border | set(rng.sample(inside, inner_walls))
        floor = sorted(set(inside) - walls)
        goals = frozenset(rng.sample(floor, boxes))
        player = rng.choice([pos for pos in floor if pos not in goals])
        board = Board(size, size, frozenset(walls), goals, goals, player) # boxes start on goals

        reached, stack = {player}, [player] # keep the floor connected
        while stack:
            pos = stack.pop()
            for direction in DIRECTIONS:
                dest = neighbor(board, pos, direction)
                if dest is not None and dest not in walls and dest not in reached:
                    reached.add(dest)
                    stack.append(dest)
        if len(reached) != len(floor):
            continue
        # check that at least one box has room for a pull
        can_pull = any(reverse_move(Board(size, size, board.walls, goals, goals, pos), "pull_" + d)
                       is not None for pos in floor if pos not in goals for d in DIRECTIONS)
        if can_pull:
            return board
    raise ValueError("could not sample a usable solved board; try fewer walls")


def random_puzzle(start, steps, seed):
    if not start.solved or steps < 0:
        raise ValueError("need a solved start and nonnegative steps")
    rng = random.Random(seed)
    board, actions = start, []
    for _ in range(steps):
        legal = legal_reverse_actions(board)
        if not legal:
            break
        action = rng.choice(legal) # choose from legal moves
        board = reverse_move(board, action)
        actions.append(action)
    # undo the history to get a solution using normal pushes
    solution = "".join(OPPOSITE[action[-1]] for action in reversed(actions))
    if not replay(board, solution).solved:
        raise AssertionError("reverse generation produced a bad solution")
    return Puzzle(board, start, actions, solution)
