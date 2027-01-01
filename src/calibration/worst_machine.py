"""Per-run machine extrema for the selected incremental STOP experiments."""
import json
import math
from functools import lru_cache
from pathlib import Path


def score(record, model):
    result = record['models'][model]
    if 'performance' in result:
        return result['performance']
    if 'ground_truth_label' in record and 'predicted_label' in result:
        return 100 * (record['ground_truth_label'] == result['predicted_label'])
    return 100 * result['correct']


@lru_cache(maxsize=2)
def scores(scenario, reference, profiles):
    """Match each hardware outcome to the reference input row, as in hardware.h."""
    if scenario == 'Yolo-low':
        task, key, models = 'yolo', 'image', ('nano','medium','large')
    else:
        task, key, models = 'whisper', 'demand_id', ('tiny','base','small')
    by_gpu = {}
    for gpu, path in profiles:
        rows = json.loads((Path(path)/task/'demands.json').read_bytes())
        by_gpu[gpu] = {r[key]: tuple(score(r,m) for m in models) for r in rows}
        if len(by_gpu[gpu]) != len(rows):
            raise ValueError(f'Duplicate identifiers for {gpu}')
    return {gpu: [lookup[k] for k in by_gpu[reference]] for gpu,lookup in by_gpu.items()}


def machine_extrema(folder, row, means):
    cfg = json.loads((folder/'config.json').read_bytes())
    spec = json.loads((folder.parents[3]/'profiles.json').read_bytes())
    outcomes = scores(row['scenario'], spec['reference'], tuple(sorted(spec['profiles'].items())))
    lookup = [outcomes[gpu] for gpu in cfg['profile_k']]
    k = int(row['K'])
    count, points = [0]*k, [0.]*k
    totals = {metric: [0.]*k for metric in ('Q_k','emission_k','response_time_k')}
    for t in range(300):
        d = json.loads((folder/f't={t}.json').read_bytes())
        for metric, sums in totals.items():
            for i,value in enumerate(d[metric]):
                sums[i] += value
        for demand,machine,model in d['assignments']:
            points[machine] += lookup[machine][demand][model]
            count[machine] += 1
    if sum(count) != int(row['served']) or not math.isclose(sum(points)/sum(count), means['performance']):
        raise ValueError(f'Assignment totals disagree in {folder}')
    values = {'throughput': means['throughput']}
    for metric,sums in totals.items():
        if not math.isclose(sum(sums)/(300*k),means[metric]):
            raise ValueError(f'Fleet average disagrees for {metric} in {folder}')
        worst = max(range(k),key=sums.__getitem__)
        values[metric] = sums[worst]/300
        values[metric+'_machine'] = worst
    for metric,key in [('emission_k','worst_mean_carbon'),('response_time_k','worst_mean_delay')]:
        if not math.isclose(values[metric],float(row[key])):
            raise ValueError(f'Budget check disagrees in {folder}')
    # Score is undefined on a machine with no assignments.
    worst = min((i for i in range(k) if count[i]),key=lambda i: points[i]/count[i])
    values.update(performance=points[worst]/count[worst],performance_machine=worst,
                  performance_count=count[worst])
    return values
