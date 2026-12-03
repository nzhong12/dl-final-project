import argparse

from board import mirror, render
from generate import make_solved_board, random_puzzle
from reward import grade
from solve import solve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    puzzle = random_puzzle(make_solved_board(args.seed), args.steps, args.seed + 1)
    print("solved starting board\n" + render(puzzle.start))
    print("\ngenerated puzzle\n" + render(puzzle.board))
    print("\nhorizontal mirror\n" + render(mirror(puzzle.board)))
    print("\na known solution:", puzzle.solution)
    print("reverse pulls:", puzzle.pulls)
    scored = grade(puzzle.board, "mirror")
    original, reflected = scored.searches
    print("\noriginal A*:", original.status, original.expanded)
    print("mirror A*:", reflected.status, reflected.expanded)
    print("generator A reward:", original.expanded if original.status == "solved" else 0)
    print("generator B reward:", scored.reward)
    for method, order in [("astar", "RDLU"), ("bfs", "URDL")]:
        result = solve(puzzle.board, method, order)
        print(method, order, result.status, result.expanded)


if __name__ == "__main__":
    main()
