"""Diagnose the 300-round calibration pilots from their saved round logs."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean


def diagnose(job):
    row, root = job
    folder = (root / f"seed-{row['seed']}" / row['scenario'] / row['mode']
              / f"V-{row['V']}" / f"K-{row['K']}")
    cfg = json.loads((folder / 'config.json').read_bytes())
    if cfg.get("performance_weighting", "arrival") != "arrival":
        raise ValueError("Piecewise scaling diagnostics require arrival weighting. Use compare.py for served runs.")
    low, high = (85, 95) if row['scenario'].startswith('Yolo') else (93, 96)
    result = {key: row[key] for key in ('scenario', 'mode', 'seed', 'K', 'V')}
    active = outside = served = 0
    scaled = normalized = raw_normalized = raw = 0.0
    for start in range(0, 300, 100):
        queues = {key: [] for key in ('Q_s', 'Z', 'W', 'Y')}
        carbon = [0.0] * int(row['K'])
        delay = [0.0] * int(row['K'])
        scores = count = 0
        for t in range(start, start + 100):
            step = json.loads((folder / f't={t}.json').read_bytes())
            n = sum(step['throughput'])
            count += n
            scores += n * (step['performance'] or 0)
            for score in step['performance_j']:
                if score is not None:
                    active += 1
                    outside += not low <= score <= high
            scaled += step['x_at_delta']
            normalized += step['x_at_delta'] / step['arrivals']
            raw_normalized += n * (cfg["P_avg_original"] - (step["performance"] or 0)) / step["arrivals"]
            for k, rate in enumerate(cfg['FLOPS_k']):
                carbon[k] += step['emission_k'][k]
                delay[k] += step['response_time_k'][k]
            queues['Q_s'].append(max(q / rate for q, rate in zip(step['Q_k'], cfg['FLOPS_k'])))
            for key in ('Z', 'W'):
                queues[key].append(max(step[key + '_k']))
            queues['Y'].append(step['Y'])
        served += count
        raw += count * cfg['P_avg_original'] - scores
        result[f'carbon_pct_{start}'] = max(carbon) / cfg['C_avg'] - 100
        result[f'delay_pct_{start}'] = max(delay) / cfg['R_avg'] - 100
        result[f'shortfall_pp_{start}'] = cfg['P_avg_original'] - scores / count if count else None
        for key, values in queues.items():
            result[f'{key}_{start}'] = mean(values)
    if served != int(row['served']) or abs(raw / served - (float(row['target']) - float(row['score']))) > 1e-8:
        raise ValueError(f'Logs do not match {folder}')
    result.update(active=active, outside=outside, raw_fail=raw > 0,
                  normalized_raw_fail=raw_normalized > 0, scaled_fail=scaled > 0,
                  normalized_fail=normalized > 0)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--incremental-root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    with args.runs.open() as stream:
        jobs = [(row, args.incremental_root if row['mode'] == 'incremental'
                 and args.incremental_root else args.root) for row in csv.DictReader(stream)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(diagnose, jobs))
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
