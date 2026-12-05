import heapq
import itertools
import time
from dataclasses import dataclass
from functools import lru_cache

from board import DIRECTIONS, forward_move


@dataclass
class SearchResult:
    status: str
    expanded: int
    generated: int
    solution: str | None
    seconds: float


def solve(board, method="astar", order="LURD", max_expansions=10000, time_limit=None, tie_break="low_h"):
    if method not in ("astar", "bfs", "greedy") or len(order) != 4 or set(order) != set(DIRECTIONS):
        raise ValueError("method must be astar/bfs/greedy and order must contain U,D,L,R once")
    if max_expansions < 0 or (time_limit is not None and time_limit <= 0):
        raise ValueError("invalid search budget")
    if tie_break not in ("fifo", "low_h", "left", "right"):
        raise ValueError("tie_break must be fifo, low_h, left or right")
    if len(board.boxes) > 4:
        raise ValueError("this starter heuristic supports at most four boxes")
    started = time.perf_counter()
    expanded, generated = 0, 1
    counter = itertools.count()
    goals = tuple(sorted(board.goals))
    goal_orders = tuple(itertools.permutations(goals))

    @lru_cache(maxsize=None)
    def heuristic(boxes):
        if method == "bfs":
            return 0 # without a heuristic, the queue searches by move depth
        positions = tuple(sorted(boxes))
        # best matching of boxes to goals; mirroring keeps this distance the same
        return min(sum(abs(a // board.width - b // board.width) +
                       abs(a % board.width - b % board.width) for a, b in zip(positions, targets))
                   for targets in goal_orders)

    def tie_priority(current, h):
        # A deliberate stress test: direction matters only when f values tie.
        if tie_break == "left":
            return current.player % current.width
        if tie_break == "right":
            return -(current.player % current.width)
        return h if tie_break == "low_h" else 0

    start = board.state
    best = {start: 0}
    parents = {start: None}
    initial_h = heuristic(board.boxes)
    queue = [(initial_h, tie_priority(board, initial_h), next(counter), 0, board)]

    def result(status, moves=None):
        return SearchResult(status, expanded, generated, moves, time.perf_counter() - started)

    while queue:
        if time_limit is not None and time.perf_counter() - started >= time_limit:
            return result("time_limit")
        _, _, _, distance, current = heapq.heappop(queue)
        state = current.state
        # skip old queue entries if we already found a shorter route
        if best.get(state) != distance:
            continue
        if current.solved:
            moves = []
            # trace the path back, then reverse it for the player
            while parents[state] is not None:
                state, action = parents[state]
                moves.append(action)
            return result("solved", "".join(reversed(moves)))
        if expanded >= max_expansions:
            return result("node_limit")
        expanded += 1 # count positions we actually expand
        for action in order:
            child = forward_move(current, action)
            if child is None:
                continue
            child_state = child.state
            child_distance = distance + 1
            # Greedy graph search keeps its first route to each state. Unlike
            # A*, it does not promise a shortest solution or reopen shorter paths.
            if method == "greedy" and child_state in best:
                continue
            if child_distance >= best.get(child_state, float("inf")):
                continue
            best[child_state] = child_distance
            parents[child_state] = (current.state, action)
            generated += 1
            h = heuristic(child.boxes)
            priority = h if method == "greedy" else child_distance + h
            # Secondary priority only breaks ties in the selected search rule.
            tie = tie_priority(child, h)
            heapq.heappush(queue, (priority, tie, next(counter), child_distance, child))
    return result("exhausted")
