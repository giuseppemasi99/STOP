"""Reconstruct gross V=5 emissions, STOP shortcuts and carbon queue balances."""
import argparse
import csv
import math
from pathlib import Path

from sweep import HARDWARE, read


def work_table(task):
    profiles = read(HARDWARE/'profiles.json')
    root = HARDWARE/profiles['profiles'][profiles['reference']]
    models = ['nano', 'medium', 'large'] if task == 'Yolo' else ['tiny', 'small', 'medium', 'large']
    return [[row['models'][name]['gflops'] for name in models]
            for row in read(root/task.lower()/'demands.json')]


def analyze(folder, work):
    cfg = read(folder/'config.json')
    if cfg['performance_weighting'] != 'served' or cfg['execution'] != 'gross' or cfg['V'] != 5:
        raise ValueError(folder)
    n = cfg['n_machines']
    previous = {key: [0.] * n for key in ('Q_k', 'W_k', 'Z_k')}
    ratios = [[] for _ in range(n)]
    predicted = [0.] * n
    shortcut = [0.] * n
    last_zero = [0] * n
    for t in range(300):
        step = read(folder/f't={t}.json')
        empty = [k for k in range(n) if all(previous[key][k] == 0 for key in ('Q_k', 'W_k', 'Z_k'))]
        winner = max(empty, key=cfg['FLOPS_k'].__getitem__, default=None)
        if empty and len(step['assignments']) != step['arrivals']:
            raise ValueError(f'Incomplete shortcut in {folder}, {t}')
        for i, k, j in step['assignments']:
            if empty and (k != winner or j != len(work[i])-1):
                raise ValueError(f'Unexpected shortcut in {folder}, {t}')
            predicted[k] += work[i][j] * cfg['energy_wh_per_gflop_k'][k] * 3600
        for k, grams in enumerate(step['emission_k']):
            factor = cfg['CI_k'][k] * cfg['PUE_k'][k] / 3.6e6
            ratio = grams / cfg['C_avg']
            if not math.isclose(grams, step['energy_j_k'][k]*factor, abs_tol=1e-12):
                raise ValueError('Emission conversion mismatch')
            z = max(0., previous['Z_k'][k] + 100*(ratio-1))
            if not math.isclose(z, step['Z_k'][k], abs_tol=1e-8):
                raise ValueError('Carbon queue mismatch')
            if step['Z_k'][k] == 0:
                last_zero[k] = t+1
            if winner == k:
                shortcut[k] += ratio
            ratios[k].append(ratio)
        previous = step
    for k, series in enumerate(ratios):
        factor = cfg['CI_k'][k] * cfg['PUE_k'][k] / 3.6e6
        total = sum(series)
        yield dict(country=cfg['country_k'][k], profile=cfg['profile_k'][k],
                   intensity=cfg['CI_k'][k], pue=cfg['PUE_k'][k],
                   actual_ratio=total/300, estimated_ratio=predicted[k]*factor/(300*cfg['C_avg']),
                   shortcut_share=shortcut[k]/total if total else 0,
                   active_rounds=sum(x>0 for x in series), peak_ratio=max(series),
                   first_200_ratio=sum(series[:200])/200, last_100_ratio=sum(series[200:])/100,
                   last_zero_after=last_zero[k], final_debt_slots=previous['Z_k'][k]/100,
                   excess_slots=total-300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('rotations', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    work = {task: work_table(task) for task in ('Yolo', 'Whisper')}
    paired = {}
    rows = []
    for shift, root in enumerate([args.baseline, args.rotations/'rotation-1', args.rotations/'rotation-2']):
        with (root/'runs.csv').open() as stream:
            for r in csv.DictReader(stream):
                if r['V'] != '5' or r['mode'] != 'gross':
                    continue
                folder = root/f"seed-{r['seed']}"/r['scenario']/'gross'/'V-5'/f"K-{r['K']}"
                for machine in analyze(folder, work[r['scenario'].split('-')[0]]):
                    key = (r['scenario'], r['seed'], r['K'], machine['country'])
                    pair = paired.setdefault(key, {})
                    pair[machine['profile']] = (r['arrivals'], r['C_avg'], r['R_avg'], machine['pue'])
                    rows.append(dict(rotation=shift, scenario=r['scenario'], seed=r['seed'], K=r['K'], **machine))
    if len(paired) != 300 or any(len(p)!=3 or len(set(p.values()))!=1 for p in paired.values()):
        raise ValueError('Unpaired rotations')
    with args.out.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
