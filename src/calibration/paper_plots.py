"""Plot the measured STOP replay using the Figures 1–5 notebook conventions."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

MACHINES = range(3, 8)
MODES = ('gross', 'incremental')
COLORS = {'gross': [1, 0, .3], 'incremental': [0, .5, 1]}
METRICS = ['throughput', 'Q_k', 'emission_k', 'response_time_k', 'performance']
LABELS = ['Accepted (%)', r'$Q_k(t)$ (GOp)', r'$C_k(t)$ (gCO$_2$e)', r'$R_k(t)$ (s)', 'Accuracy (%)']
TARGET = dict(emission_k='C_avg', response_time_k='R_avg', performance='P_avg')


# From src/scripts/notebooks/plots.ipynb, also used in plots_et.ipynb.
def get_positions(machines, methods, gap=.1):
    positions = {}
    for i, n_m in enumerate(machines):
        positions[n_m] = {}
        base = i * (len(methods) + gap)
        for j, method in enumerate(methods):
            positions[n_m][method] = base + j
    return positions


def get_data(folder, row, case):
    cfg = json.loads((folder/'config.json').read_bytes())
    for key in ('C_avg', 'R_avg', 'P_avg'):
        if cfg[key] != case[key]:
            raise ValueError(f'Unexpected {key} in {folder}')
    if (cfg['method'] != 'STOP' or cfg['execution'] != row['mode'] or
            cfg['seed'] != int(row['seed']) or cfg['n_machines'] != int(row['K']) or
            cfg['V'] != case.get('V', 5) or cfg['performance_weighting'] != 'served' or
            cfg['max_demands_per_round'] != case['max_arrivals'] + 1):
        raise ValueError(f'Unexpected configuration in {folder}')
    totals = dict.fromkeys(('Q_k', 'emission_k', 'response_time_k', 'elapsed_time'), 0.)
    arrivals = served = 0
    score = 0.
    for t in range(300):
        d = json.loads((folder/f't={t}.json').read_bytes())
        if d['t'] != t:
            raise ValueError(f'Wrong round in {folder}')
        for key in totals:
            totals[key] += d[key] if key == 'elapsed_time' else sum(d[key])/int(row['K'])
        arrivals += d['arrivals']
        count = sum(d['throughput'])
        served += count
        if count:
            score += count*d['performance']
    if (served != int(row['served']) or arrivals != int(row['arrivals']) or
            not math.isclose(score/served, float(row['score']))):
        raise ValueError(f'Run totals disagree in {folder}')
    return dict(throughput=100*served/arrivals, performance=score/served,
                **{k: v/300 for k,v in totals.items()})


def load(root, cases):
    data = {}
    with (root/'runs.csv').open() as stream:
        for row in csv.DictReader(stream):
            label, mode, k, seed = row['scenario'], row['mode'], int(row['K']), int(row['seed'])
            key = label, mode, k, seed
            if key in data:
                raise ValueError(f'Duplicate {key}')
            path = root/f'seed-{seed}'/label/mode/'V-5'/f'K-{k}'
            data[key] = get_data(path, row, cases[label])
    seeds = sorted({key[-1] for key in data})
    if not seeds or set(data) != {(s,m,k,i) for s in cases for m in MODES for k in MACHINES for i in seeds}:
        raise ValueError('Incomplete paired experiment')
    return data, seeds


# Adapted from plot_single in plots.ipynb and plots_et.ipynb for two STOP modes.
def panel(ax, data, seeds, scenario, case, metric, ylabel, modes=MODES, colors=COLORS):
    positions = get_positions(MACHINES, modes)
    for mode in modes:
        values = [[data[scenario,mode,k,i][metric] for i in seeds] for k in MACHINES]
        color = colors[mode]
        ax.boxplot(values, positions=[positions[k][mode] for k in MACHINES],
                   medianprops=dict(color='black'), boxprops=dict(facecolor=color, color=color),
                   capprops=dict(color=color), whiskerprops=dict(color=color),
                   flierprops=dict(markeredgecolor=color, markersize=3), widths=.5, patch_artist=True)
    for k in list(MACHINES)[:-1]:
        ax.axvline((max(positions[k].values()) + min(positions[k+1].values()))/2,
                   color='black', linewidth=.8, alpha=.3)
    ax.set_xticks([np.mean(list(positions[k].values())) for k in MACHINES], labels=list(MACHINES))
    ax.set_xlabel('Machines')
    ax.set_ylabel(ylabel)
    if metric in TARGET:
        ax.axhline(case[TARGET[metric]], color='black', linestyle=':')
    if metric in ('Q_k', 'response_time_k'):
        ax.set_yscale('log')
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    if metric == 'throughput':
        ax.set_ylim(0,100)
    elif metric in ('emission_k', 'elapsed_time'):
        ax.set_ylim(bottom=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cases = {c['model']+'-'+c['regime']: c for c in json.loads((args.root/'scenarios.json').read_bytes())}
    data, seeds = load(args.root, cases)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'metrics.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['scenario','mode','K','seed',*METRICS,'elapsed_time'])
        for key, values in sorted(data.items()):
            writer.writerow([*key, *(values[m] for m in METRICS), values['elapsed_time']])
    handles = [Patch(color=COLORS[m], label='STOP · '+m) for m in MODES]
    handles.append(Line2D([],[],color='black',linestyle=':',label='Target'))
    with PdfPages(args.out/'figures.pdf') as pdf:
        fig, axes = plt.subplots(4,5,figsize=(17,13))
        fig.subplots_adjust(left=.058,right=.988,top=.897,bottom=.073,wspace=.50,hspace=.74)
        fig.text(.058,.962,'STOP    /    Measured inference with recalibrated thresholds',size=18,weight='bold')
        fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.984),ncols=3,frameon=False)
        for i, (scenario, case) in enumerate(cases.items()):
            name = case['model'].replace('Yolo','YOLO')
            caption = (f"Fig. {i+1}     {name}     •     Amax = {case['max_arrivals']:,}     •     "
                       f"C = {case['C_avg']:.5f} gCO₂e/s     •     R = {case['R_avg']:.3f} s     •     P = {case['P_avg']:.2f}%")
            fig.text(.058,axes[i,0].get_position().y1+.017,caption,weight='bold',size=12)
            for ax, metric, label in zip(axes[i],METRICS,LABELS):
                panel(ax,data,seeds,scenario,case,metric,label)
        fig.text(.058,.012,f"Boxes summarize {len(seeds)} seeds. Queue, carbon and response are fleet means over 300 rounds. Accuracy weights assigned demands equally. Axis ranges vary by row.")
        fig.savefig(args.out/'figures.png',dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axes = plt.subplots(1,2,figsize=(10,4.2))
        fig.subplots_adjust(top=.72,bottom=.22,wspace=.32,left=.10,right=.98)
        fig.text(.05,.91,'Fig. 5    /    STOP execution time',size=15,weight='bold')
        fig.legend(handles=handles[:2],loc='upper right',bbox_to_anchor=(.99,.97),ncols=2,frameon=False)
        for ax, scenario in zip(axes,('Yolo-low','Whisper-high')):
            panel(ax,data,seeds,scenario,cases[scenario],'elapsed_time','Elapsed time (s)')
            ax.set_title(scenario.split('-')[0].replace('Yolo','YOLO')+'   ·   Amax = 1,000')
        fig.text(.05,.045,'Each observation is the mean solver time over 300 rounds. Concurrent simulation jobs affect timing.',size=10)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == '__main__':
    main()
