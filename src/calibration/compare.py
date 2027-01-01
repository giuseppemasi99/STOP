"""Compare paired STOP weighting experiments and attribute per-machine carbon excess."""
import argparse
import csv
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean


def inspect(job):
    root, row = job
    folder = (root / f"seed-{row['seed']}" / row['scenario'] / row['mode']
              / f"V-{row['V']}" / f"K-{row['K']}")
    cfg = json.loads((folder / 'config.json').read_bytes())
    totals = [0.] * int(row['K'])
    y = deficit = 0.
    for t in range(300):
        step = json.loads((folder / f't={t}.json').read_bytes())
        for k, grams in enumerate(step['emission_k']):
            totals[k] += grams
        count = cfg.get('reference_arrivals', step['arrivals'])
        change = step['x_at_delta'] / count
        deficit += change
        y = max(0., y + 100 * change / cfg['accuracy_normalization'])
        if not math.isclose(y, step['Y'], abs_tol=1e-7):
            raise ValueError(f'Queue mismatch in {folder}, round {t}')
    if cfg.get('performance_weighting', 'arrival') != row['weighting']:
        raise ValueError(f'Weighting mismatch in {folder}')
    ratios = [g / (300 * cfg['C_avg']) for g in totals]
    if not math.isclose(max(totals)/300, float(row['worst_mean_carbon'])):
        raise ValueError(f'Carbon mismatch in {folder}')
    row['queue_disagrees'] = (deficit <= 0) != (row['performance_ok'] == 'True')
    return row, list(zip(cfg['country_k'], cfg['profile_k'], ratios))


def save(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrival', nargs='+', type=Path, required=True)
    parser.add_argument('--served', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    jobs = []
    paired = defaultdict(dict)
    for weighting, roots in [('arrival', args.arrival), ('served', [args.served])]:
        for root in roots:
            with (root / 'runs.csv').open() as stream:
                for r in csv.DictReader(stream):
                    if int(r['V']) > 25:
                        continue
                    key = tuple(r[k] for k in ('scenario', 'mode', 'seed', 'K', 'V'))
                    if weighting in paired[key]:
                        raise ValueError(f'Duplicate {key}')
                    paired[key][weighting] = tuple(r[k] for k in ('arrivals','target','C_avg','R_avg'))
                    jobs.append((root, dict(r, weighting=weighting)))
    if any(len(pair) != 2 or len(set(pair.values())) != 1 for pair in paired.values()):
        raise ValueError('Unpaired runs or budgets')
    groups = defaultdict(list)
    sites = defaultdict(list)
    runs = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for r, machines in pool.map(inspect, jobs):
            runs.append(r)
            key = r['weighting'], r['mode'], int(r['V'])
            groups[key].append(r)
            for country, profile, ratio in machines:
                sites[key + (country, profile)].append(ratio)
    summary = []
    checks = ['carbon_ok', 'delay_ok', 'performance_ok']
    for (weighting, mode, v), rows in sorted(groups.items()):
        summary.append(dict(weighting=weighting, mode=mode, V=v, runs=len(rows),
                            acceptance_pct=mean(float(r['acceptance_pct']) for r in rows),
                            **{k: sum(r[k]=='True' for r in rows) for k in checks},
                            all_ok=sum(all(r[k]=='True' for k in checks) for r in rows),
                            queue_disagrees=sum(r['queue_disagrees'] for r in rows)))
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out/'paired.csv', runs)
    save(args.out/'comparison.csv', summary)
    save(args.out/'carbon.csv', [
        dict(weighting=w, mode=m, V=v, country=c, profile=p, machines=len(values),
             over_budget=sum(x>1 for x in values), worst_pct=100*(max(values)-1))
        for (w,m,v,c,p), values in sorted(sites.items())])


if __name__ == '__main__':
    main()
