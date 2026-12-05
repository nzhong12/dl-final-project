from dataclasses import dataclass

from board import mirror
from solve import SearchResult, solve


@dataclass
class Grade:
    reward: float
    usable: bool
    searches: list[SearchResult]


def grade(board, setting="single", order="LURD", max_expansions=10000, method="astar"):
    if setting not in ("single", "mirror"):
        raise ValueError("setting must be single or mirror")
    boards = [board] if setting == "single" else [board, mirror(board)]
    # keep the solver settings identical for both orientations
    searches = [solve(b, method=method, order=order, max_expansions=max_expansions) for b in boards]
    usable = all(s.status == "solved" for s in searches)
    # hitting the limit doesn't tell us the actual difficulty
    reward = sum(s.expanded for s in searches) / len(searches) if usable else 0.0
    return Grade(reward, usable, searches)
