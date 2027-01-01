"""Screen on three machines, then check every surviving V on fleets of four to seven."""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse

from sweep import ROOT, run, read, save

GRID = {'Yolo': [i/100 for i in range(26, 61) if i%5]+[.65,.7,.75,.8,.9],
        'Whisper': [4950]+list(range(5100,8100,100))+[8500,9000,9500]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=48)
    args = parser.parse_args()
    base = args.output.resolve()
    base.mkdir(exist_ok=False, parents=True)
    cases = read(ROOT/'results-low-v-main/scenarios.json')
    save(base/'scenarios.json', cases)
    for seed in range(30):
        folder = base/f'seed-{seed}'
        folder.mkdir()
        for name in ['profiles.json','countries.json']:
            save(folder/name, read(ROOT/'results-low-v-main'/folder.name/name))
    with ThreadPoolExecutor(args.jobs) as pool, (base/'runs.csv').open('w') as stream:
        writer = None
        candidates = [(c,v) for c in cases for v in GRID[c['model']]]
        for sizes in ([3],range(4,8)):
            failed = set()
            jobs = ((ROOT/'build-sweep/STOP',base,c,seed,k,v,'incremental','served')
                    for (c,v),k,seed in product(candidates,sizes,range(30)))
            for row in pool.map(run,jobs):
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=row,lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if not all(row[key] for key in ('performance_ok','delay_ok','carbon_ok')):
                    failed.add((row['scenario'],row['V']))
            candidates = [(c,v) for c,v in candidates if (c['model']+'-low',v) not in failed]
            print('Passed through',max(sizes),[(c['model'],v) for c,v in candidates],flush=True)


if __name__ == '__main__':
    main()
