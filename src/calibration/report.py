"""Summarize the fixed V=5 main experiment and plot individual seeds."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sweep import read, FLEETS

SCENARIOS = ['Yolo-low', 'Yolo-high', 'Whisper-low', 'Whisper-high']
MODES = ['gross', 'incremental']
COLORS = ['#15558b', '#c65322']


def save(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def collect(root):
    with (root/'runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = set(product(SCENARIOS, MODES, FLEETS, [17, 18, 19]))
    for r in rows:
        k, seed = int(r['K']), int(r['seed'])
        keys.remove((r['scenario'], r['mode'], k, seed))
        folder = root/f'seed-{seed}'/r['scenario']/r['mode']/'V-5'/f'K-{k}'
        cfg = read(folder/'config.json')
        last = read(folder/'t=299.json')
        if (cfg['performance_weighting'] != 'served' or cfg['V'] != 5 or
                r['V'] != '5' or cfg['method'] != 'STOP' or last['t'] != 299):
            raise ValueError(folder)
        r.update(assigned_per_s=int(r['served'])/300,
                 score_margin_pp=float(r['score'])-float(r['target']),
                 carbon_pct=100*float(r['worst_mean_carbon'])/float(r['C_avg']),
                 delay_pct=100*float(r['worst_mean_delay'])/float(r['R_avg']),
                 final_max_Z=max(last['Z_k']), final_max_W=max(last['W_k']), final_Y=last['Y'])
    if keys:
        raise ValueError(f'Missing runs {keys}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--title')
    args = parser.parse_args()
    rows = collect(args.root)
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out/'runs.csv', rows)
    summary = []
    cases = read(args.root/'scenarios.json')
    paper = all('P_avg' in case for case in cases)
    maxima = {case['model']+'-'+case['regime']: case['max_arrivals'] for case in cases}
    metrics = ['acceptance_pct', 'score_margin_pp', 'delay_pct', 'carbon_pct']
    labels = ['Accepted (%)', 'Score above\ntarget (pp)', 'Response time\n(% of budget)', 'Carbon emissions\n(% of budget)']
    if paper:
        metrics.insert(1, 'assigned_per_s')
        labels.insert(1, 'Assigned / s')
        labels[2] = 'Score minus\ntarget (pp)'
    fig, axes = plt.subplots(len(metrics), 4, figsize=(13, 11 if paper else 9),
                             sharex=True, sharey=False if paper else 'row')
    for col, scenario in enumerate(SCENARIOS):
        axes[0,col].set_title(scenario.replace('Yolo','YOLO').replace('-', '  ·  '), weight='bold')
        if paper:
            axes[0,col].set_title(f"{scenario.split('-')[0].replace('Yolo','YOLO')}  ·  Amax = {maxima[scenario]:,}", weight='bold')
        for mode, color, offset in zip(MODES, COLORS, [-.055, .055]):
            groups = [[r for r in rows if r['scenario']==scenario and r['mode']==mode and
                       int(r['K'])==k] for k in FLEETS]
            for k, group in zip(FLEETS, groups):
                fields = metrics + ['assigned_per_s', 'score', 'worst_mean_delay', 'worst_mean_carbon',
                                    'max_final_backlog_s', 'final_max_Z', 'final_max_W', 'final_Y']
                summary.append(dict(scenario=scenario, mode=mode, K=k,
                                    **{f: mean(float(r[f]) for r in group) for f in fields},
                                    **{f: sum(r[f]=='True' for r in group)
                                       for f in ['carbon_ok','performance_ok','delay_ok']}))
            for i, field in enumerate(metrics):
                ax = axes[i,col]
                series = [[float(r[field]) for r in group] for group in groups]
                ax.plot([k+offset for k in FLEETS], list(map(mean, series)), color=color, lw=2)
                for k, values in zip(FLEETS, series):
                    ax.scatter([k+offset]*3, values, s=14, alpha=.65, color=color)
        for i, ax in enumerate(axes[:,col]):
            ax.set_xticks(list(FLEETS))
            ax.set_xlim(2.7,7.3)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
            if metrics[i] in ('score_margin_pp', 'delay_pct', 'carbon_pct'):
                ax.axhline(0 if metrics[i]=='score_margin_pp' else 100, ls='--', color='#555555', lw=1)
            if col==0:
                ax.set_ylabel(labels[i])
    save(args.out/'summary.csv', summary)
    fig.subplots_adjust(left=.09,right=.985,bottom=.115,top=.86,wspace=.26 if paper else .12,hspace=.22)
    title = 'STOP  /  Measured profiles with paper thresholds' if paper else 'STOP  /  Fleet size and service quality'
    fig.text(.09,.949,args.title or title,size=19,weight='bold')
    fig.text(.09,.912,'V = 5    •    300 one-second rounds    •    Lines show means across three seeds. Dots show individual runs.')
    fig.legend(handles=[Line2D([],[],color=c,lw=3,label=m.capitalize()) for c,m in zip(COLORS,MODES)],
               loc='upper right',bbox_to_anchor=(.98,.978),ncol=2,frameon=False)
    fig.supxlabel('Machines',y=.06,fontsize=11)
    fig.text(.09,.02,'Dashed lines mark targets. Response and carbon use the highest machine average in each run, including idle rounds.',size=10)
    fig.savefig(args.out/'fleet.png',dpi=150)
    if paper:
        fig.savefig(args.out/'fleet.pdf')


if __name__ == '__main__':
    main()
