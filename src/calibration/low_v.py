"""Paired analytical dispatch runs for the two lower arrival caps."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from sweep import ROOT, HARDWARE, FLEETS, placement, read, save, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=24)
    parser.add_argument('--values', nargs='+', default=['0.1','1','5','10','25','100','500','2500'])
    parser.add_argument('--model', choices=['Yolo', 'Whisper'])
    args = parser.parse_args()
    if any(float(v) <= 0 for v in args.values) or len(set(map(float, args.values))) != len(args.values):
        parser.error('Choose distinct positive V values')
    base = args.output.resolve()
    cases = [c for c in read(ROOT/'experiments/thresholds/scenarios.json') if c['regime']=='low'
             and (not args.model or c['model']==args.model)]
    base.mkdir(parents=True, exist_ok=False)
    save(base/'scenarios.json', cases)
    source = ROOT/'results-paper'
    seeds = range(30)
    for seed in seeds:
        folder = base/f'seed-{seed}'
        folder.mkdir()
        if seed in (17,18,19):
            countries = read(source/folder.name/'countries.json')
            profiles = read(source/folder.name/'profiles.json')
            profiles['dispatcher'] = read(HARDWARE/'profiles.json')['dispatcher']
        else:
            countries, profiles = placement(seed-17, seed, source/'profiles')
        save(folder/'countries.json', countries)
        save(folder/'profiles.json', profiles)
    jobs = ((ROOT/'build-sweep/STOP', base, case, seed, k, v, mode, 'served')
            for seed,case,v,k,mode in product(seeds, cases, args.values, FLEETS, ('gross','incremental')))
    with ThreadPoolExecutor(args.jobs) as pool, (base/'runs.csv').open('w') as stream:
        for i,row in enumerate(pool.map(run,jobs)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            stream.flush()


if __name__ == '__main__':
    main()
