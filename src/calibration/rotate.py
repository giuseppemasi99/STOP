"""Rotate hardware at fixed sites while holding the demand seed and budgets fixed."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from sweep import FLEETS, ROOT, placement, run, save, scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    cases = list(scenarios())
    seeds = [17, 18, 19]
    for shift in (1, 2):
        base = args.output.resolve() / f'rotation-{shift}'
        base.mkdir(parents=True)
        for rep, seed in enumerate(seeds):
            countries, profiles = placement(rep + shift, seed)
            layout = base / f'seed-{seed}'
            layout.mkdir()
            save(layout/'countries.json', countries)
            save(layout/'profiles.json', profiles)
        jobs = product([ROOT/'build-sweep/STOP'], [base], cases, seeds, FLEETS,
                       [5], ['gross'], ['served'])
        with ThreadPoolExecutor(args.jobs) as pool, (base/'runs.csv').open('w') as stream:
            for i, row in enumerate(pool.map(run, jobs)):
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':
    main()
