"""train and evaluate both rewards on 8x8 boards with three boxes."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parent
    records = []

    def run(name, script, *options):
        command = [sys.executable, str(repo / script), *map(str, options)]
        print(f'starting {name}', flush=True)
        started = time.perf_counter()
        with (root / f'{name}.log').open('w') as log:
            process = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        records.append(dict(name=name, command=command, seconds=time.perf_counter() - started,
                            returncode=process.returncode))
        (root / 'runs.json').write_text(json.dumps(records, indent=2) + '\n')
        if process.returncode:
            raise RuntimeError(f'{name} failed; see {root / (name + ".log")}')
        print(f'finished {name} in {records[-1]["seconds"]:.1f}s', flush=True)

    # keep the old training budget; only board size, boxes and walls change
    for seed in range(3):
        for setting in ('single', 'mirror'):
            run(f'{setting}-{seed}', 'train.py', '--setting', setting,
                '--out', root / f'{setting}-{seed}', '--seed', seed,
                '--size', 8, '--boxes', 3, '--walls', 6, '--layout-seed', 7,
                '--layouts', 32, '--steps', 60, '--updates', 100, '--episodes', 32,
                '--epochs', 4, '--minibatch', 256, '--max-expansions', 10000, '--device', 'cpu')
        # use validation layouts while choosing the experiment setup
        run(f'eval-{seed}', 'evaluate_transfer.py', root, '--seed', seed, '--split', 'valid')
        run(f'orientation-{seed}', 'check_orientation.py', root, '--seed', seed, '--split', 'valid')
    run('summary', 'summarize_transfer.py', root, '--split', 'valid')
    run('lengths', 'compare_lengths.py', root, '--out', root / 'length_matched')


if __name__ == '__main__':
    main()
