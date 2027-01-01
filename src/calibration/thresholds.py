"""Replay the paper scenarios with frozen, previously approved thresholds."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from sweep import HARDWARE, ROOT, placement, read, run, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--notebook-seeds', action='store_true',
                        help='Use seeds 0 through 29 and preserve placements for seeds 17–19')
    args = parser.parse_args()
    base = args.output.resolve()
    source = args.baseline.resolve()
    cases = read(ROOT / "experiments/thresholds/scenarios.json")
    estimates = read(HARDWARE / "profiles.json")["dispatcher"]
    base.mkdir(parents=True, exist_ok=False)
    save(base/'scenarios.json', cases)
    seeds = range(30) if args.notebook_seeds else (17, 18, 19)
    for seed in seeds:
        layout = base / f'seed-{seed}'
        layout.mkdir()
        if seed in (17, 18, 19):
            for name in ('countries.json', 'profiles.json'):
                values = read(source / layout.name / name)
                if name == 'profiles.json':
                    values['dispatcher'] = estimates
                save(layout/name, values)
        else:
            countries, profiles = placement(seed - 17, seed, source/'profiles')
            save(layout/'countries.json', countries)
            save(layout/'profiles.json', profiles)
    jobs = product([ROOT/'build-sweep/STOP'], [base], cases, seeds, range(3,8),
                   [5], ['gross','incremental'], ['served'])
    with ThreadPoolExecutor(args.jobs) as pool, (base/'runs.csv').open('w') as stream:
        for i, row in enumerate(pool.map(run, jobs)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            stream.flush()


if __name__ == '__main__':
    main()
