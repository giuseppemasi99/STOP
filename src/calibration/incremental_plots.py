"""Plot the selected incremental STOP runs using the paper's boxplot conventions."""
import csv
from worst_machine import machine_extrema
import json
from pathlib import Path
from paper_plots import (MACHINES, METRICS, LABELS, PdfPages, plt, panel, get_data,
                         Patch, Line2D, COLORS)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/'results-incremental-check'
OUT = ROOT/'experiments/analytical/incremental-check'
WEIGHTS = {'Yolo-low': '0.31', 'Whisper-low': '5300'}
SEEDS = range(30)
MODE = 'incremental'


def collect():
    cases = {c['model']+'-low': c for c in json.loads((RAW/'scenarios.json').read_bytes())}
    data, worst = {}, {}
    with (OUT/'paired.csv').open() as stream:
        for row in csv.DictReader(stream):
            name, k, seed = row['scenario'], int(row['K']), int(row['seed'])
            case = cases[name]
            case['V'] = float(WEIGHTS[name])
            key = name, MODE, k, seed
            if key in data or row['mode']!=MODE or float(row['V'])!=case['V']:
                raise ValueError(key)
            folder = RAW/f'seed-{seed}'/name/MODE/f'V-{WEIGHTS[name]}'/f'K-{k}'
            values = get_data(folder,row,case)
            for column in ('carbon_pct','delay_pct','score_margin_pp'):
                values[column] = float(row[column])
            data[key] = values
            worst[key] = machine_extrema(folder,row,values)
    if set(data)!={(name,MODE,k,i) for name in WEIGHTS for k in MACHINES for i in SEEDS}:
        raise ValueError('Incomplete selected runs')
    with (OUT/'metrics.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario','mode','K','seed','V',*next(iter(data.values()))])
        for key,values in sorted(data.items()):
            writer.writerow([*key,WEIGHTS[key[0]],*values.values()])
    with (OUT/'worst-machine.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scenario','mode','K','seed','V',*next(iter(worst.values()))])
        for key,values in sorted(worst.items()):
            writer.writerow([*key,WEIGHTS[key[0]],*values.values()])
    return cases,data,worst


def combined(cases, data, worst):
    colors = {MODE: COLORS[MODE], 'worst': '#e46620'}
    both = {**data, **{(s,'worst',k,i): row for (s,_,k,i),row in worst.items()}}
    fig,axes = plt.subplots(2,5,figsize=(16,8.5))
    fig.subplots_adjust(left=.065,right=.985,top=.81,bottom=.15,wspace=.61,hspace=.78)
    fig.text(.055,.923,'STOP    /    Service quality with incremental energy',size=18,weight='bold')
    handles = [Patch(color=colors[MODE],label='Fleet'), Patch(color=colors['worst'],label='Worst machine'),
               Line2D([],[],color='black',linestyle=':',label='Target')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.966),ncols=3,frameon=False,fontsize=12)
    for i,name in enumerate(WEIGHTS):
        c = cases[name]
        title = (f"{c['model'].replace('Yolo','YOLO')}     •     Amax = {c['max_arrivals']:,}     •     "
                 f"V = {c['V']:,g}     •     C = {c['C_avg']:.5f} gCO₂e/s     •     "
                 f"R = {c['R_avg']:.3f} s     •     P = {c['P_avg']:.3f}%")
        fig.text(.065,axes[i,0].get_position().y1+.032,title,weight='bold',size=12)
        for ax,col,label in zip(axes[i],METRICS,LABELS):
            modes = (MODE,) if col == 'throughput' else (MODE,'worst')
            panel(ax,both,SEEDS,name,c,col,label,modes,colors)
    fig.text(.055,.049,'Each box covers 30 seeds. Acceptance is fleet-wide. Queue, carbon and response compare the fleet mean with the highest 300-round machine mean.',size=11)
    fig.text(.055,.023,'Accuracy compares the overall score with the lowest machine score. Its target applies to the fleet. The worst machine can differ by metric.',size=11)
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'combined.{ext}',dpi=180)
    return fig


def main():
    cases,data,worst = collect()
    legend = [Patch(color=COLORS[MODE],label='STOP · incremental'),
              Line2D([],[],color='black',linestyle=':',label='Target')]
    with PdfPages(OUT/'figures.pdf') as pdf:
        fig = combined(cases,data,worst)
        pdf.savefig(fig)
        plt.close(fig)
        for page in ('figures','worst-machine','checks'):
            checks = page == 'checks'
            extrema = page == 'worst-machine'
            fig,axes = plt.subplots(2,3 if checks else 5,figsize=(15,8.5))
            fig.subplots_adjust(left=.07,right=.982,top=.81,bottom=.128,wspace=.55 if not checks else .32,hspace=.78)
            title = 'Constraint checks by fleet size' if checks else 'Service quality by fleet size'
            if extrema:
                title = 'Worst machine for each metric'
            fig.text(.055,.923,'STOP    /    '+title,size=19,weight='bold')
            fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.99,.96),ncols=2,frameon=False)
            for i,name in enumerate(WEIGHTS):
                c = cases[name]
                caption = (f"{c['model'].replace('Yolo','YOLO')}     •     Amax = {c['max_arrivals']:,}     •     "
                           f"V = {c['V']:,g}     •     C = {c['C_avg']:.5f} gCO₂e/s     •     "
                           f"R = {c['R_avg']:.3f} s     •     P = {c['P_avg']:.3f}%")
                fig.text(.07,axes[i,0].get_position().y1+.032,caption,weight='bold',size=12)
                if checks:
                    for ax,col,label,limit in zip(axes[i],['carbon_pct','delay_pct','score_margin_pp'],
                            ['Carbon (% of budget)','Response (% of budget)','Score above target (pp)'],[100,100,0]):
                        panel(ax,data,SEEDS,name,c,col,label,(MODE,))
                        ax.axhline(limit,color='black',ls=':')
                else:
                    for ax,col,label in zip(axes[i],METRICS,LABELS):
                        source = worst if extrema else data
                        if extrema:
                            label = {'throughput':'Fleet accepted (%)', 'performance':'Lowest accuracy (%)'}.get(col,label)
                        panel(ax,source,SEEDS,name,c,col,label,(MODE,))
            note = ('Each box covers 30 seeds. Carbon and response use the highest machine average in each run. Positive score margins meet the target.'
                    if checks else 'Each box covers 30 seeds. Queue, carbon and response are fleet means over 300 rounds. Accuracy weights assigned demands equally.')
            if extrema:
                note = ('Acceptance is fleet-wide. Each run uses the highest 300-round machine mean for queue, carbon and response, selected separately.\n'
                        'Accuracy is the lowest machine score on assigned demands. Its dotted line marks the fleet target. Each box covers 30 seeds.')
            fig.text(.055,.014 if extrema else .023,note,size=11)
            fig.savefig(OUT/f'{page}.png',dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
        fig,axes = plt.subplots(1,2,figsize=(11,4.7))
        fig.subplots_adjust(top=.72,bottom=.24,wspace=.34,left=.1,right=.98)
        fig.text(.05,.89,'STOP    /    Dispatcher execution time',size=16,weight='bold')
        fig.legend(handles=legend[:1],loc='upper right',bbox_to_anchor=(.99,.96),frameon=False)
        for ax,name in zip(axes,WEIGHTS):
            c=cases[name]
            panel(ax,data,SEEDS,name,c,'elapsed_time','Elapsed time (s)',(MODE,))
            ax.set_title(f"{c['model'].replace('Yolo','YOLO')}   ·   Amax = {c['max_arrivals']:,}   ·   V = {c['V']:,g}")
        fig.text(.05,.055,'Each point represents a run mean over 300 rounds. Timing excludes inference and communication. The sweep used 60 workers.',size=10)
        fig.savefig(OUT/'timing.png',dpi=180)
        pdf.savefig(fig)
        plt.close(fig)


if __name__=='__main__':
    main()
