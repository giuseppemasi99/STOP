"""Validate the paired low-load sweeps and plot the finite-horizon trade-offs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['scenario', 'mode', 'seed', 'K']
GROUP = ['scenario', 'mode']
CHECKS = ['carbon_ok', 'delay_ok', 'performance_ok']
COLORS = {'gross': '#165687', 'incremental': '#bc491a'}


def validate(paths):
    data = []
    baseline = pd.read_csv(ROOT/'experiments/analytical/30-seeds/runs.csv')
    baseline = baseline[baseline.scenario.str.endswith('-low')].set_index(KEY).sort_index()
    for path in paths:
        df = pd.read_csv(path/'runs.csv', dtype={'V':str})
        fallbacks = []
        for r in df.itertuples():
            directory = path/f'seed-{r.seed}'/r.scenario/r.mode/f'V-{r.V}'/f'K-{r.K}'
            config = json.loads((directory/'config.json').read_bytes())
            if (config['V'] != float(r.V) or config['dispatch_estimator'] != 'analytical'
                    or config['timing'] != 'window_s/repetitions' or config['performance_weighting'] != 'served'):
                raise ValueError(directory)
            fallbacks.append((directory/'run.log').read_text().count('using exact active sets'))
        df['fallbacks'] = fallbacks
        df['V'] = df.V.astype(float)
        data.append(df)
    a = pd.concat(data,ignore_index=True)
    ref = a[a.V==5].set_index(KEY).sort_index()
    fields = [k for k in baseline if k!='max_solver_s']
    pd.testing.assert_frame_equal(ref[fields], baseline[fields], check_dtype=False, check_exact=True)
    for (scenario,v),g in a.groupby(['scenario','V']):
        cols = ['arrivals','C_avg','R_avg','target']
        pd.testing.assert_frame_equal(g.set_index(KEY).sort_index()[cols],
                                      baseline.loc[[scenario],cols],check_exact=True)
    for path in paths:
        for seed in range(30):
            for file in ('countries.json','profiles.json'):
                rel = Path(f'seed-{seed}')/file
                if json.loads((path/rel).read_bytes()) != json.loads((ROOT/'results-analytical-30'/rel).read_bytes()):
                    raise ValueError(path/rel)
    a['all_ok'] = a[CHECKS].all(axis=1)
    a['accepted_per_s'] = a.served/300
    a['carbon_pct'] = 100*a.worst_mean_carbon/a.C_avg
    a['delay_pct'] = 100*a.worst_mean_delay/a.R_avg
    a['score_margin_pp'] = a.score-a.target
    return a


def summary(a,keys):
    return a.groupby(keys+['V'],as_index=False).agg(
        runs=('seed','size'),accepted_per_s=('accepted_per_s','mean'),
        acceptance_pct=('acceptance_pct','mean'),all_ok=('all_ok','sum'),
        **{k:(k,'sum') for k in CHECKS},
        max_carbon_pct=('carbon_pct','max'),max_delay_pct=('delay_pct','max'),
        min_margin_pp=('score_margin_pp','min'),mean_final_backlog_s=('max_final_backlog_s','mean'),
        fallbacks=('fallbacks','sum'))


def select(table,keys):
    # Rank by the pass count first. A partial pass is descriptive only.
    best = table.sort_values(['all_ok','accepted_per_s'],ascending=False).drop_duplicates(keys)
    return best.assign(all_pass=best.all_ok==best.runs).sort_values(keys)


def overview(table, pdf):
    fig = plt.figure(figsize=(12,8.5))
    navy,teal = '#17344b','#006b66'
    def put(x,y,text,size=10,bold=False,color=navy,align='left'):
        fig.text(x/1200,1-y/850,text,size=size,weight='bold' if bold else 'normal',
                 color=color,ha=align,va='center')
    put(52,47,'STOP    /    ANALYTICAL DISPATCH                                      300 ONE-SECOND ROUNDS   •   3–7 MACHINES   •   30 SEEDS',10,True,teal)
    put(52,99,'Choosing the acceptance weight V',23,True)
    put(52,148,'For each workload and energy mode, maximize mean assignments per second subject to all 150 runs meeting all three targets.',11)
    put(52,179,'If every tested V fails at least once, the table shows the highest pass count, breaking ties by throughput. These rows are marked *.',11)
    xs=[52,190,360,485,620,762,880,1010,1144]
    def row(y,values,bold=False,color=navy):
        for i,v in enumerate(values):
            put(xs[i],y,v,10.5,bold,color,'left' if i<2 else 'right')
    row(235,['Workload','Mode','V','Assigned/s','Accepted','Passes','CO₂ max','Time max','Score min'],True,teal)
    for j,r in enumerate(select(table,GROUP).itertuples()):
        subset = table[(table.scenario==r.scenario)&(table['mode']==r.mode)]
        ref = subset[subset.V==5].iloc[0]
        for i,g in enumerate([ref,r]):
            row(270+j*82+i*29,[g.scenario.split('-')[0].replace('Yolo','YOLO') if not i else '',
                r.mode.capitalize() if not i else '',f'{g.V:g}'+(' *' if i and not r.all_pass else ''),
                f'{g.accepted_per_s:.2f}',f'{g.acceptance_pct:.2f}%',f'{g.all_ok}/150',
                f'{g.max_carbon_pct:.1f}%',f'{g.max_delay_pct:.1f}%',f'{g.min_margin_pp:+.3f} pp'],bool(i),teal if i and r.all_pass else navy)
    put(52,591,'Each pair starts with V = 5. Maxima use the worst machine mean relative to its budget. Score min is the smallest margin over target.',10)
    put(52,633,'What V controls',13,True,teal)
    put(52,672,'For a fixed state, STOP minimizes penalty minus V times the number assigned. Taking n additional demands is preferable when',10.5)
    put(52,698,'V exceeds the added penalty divided by n. Queues change after each decision. The empty-machine shortcut bypasses this comparison.',10.5)
    put(52,741,'This sweep uses the previous thresholds and measured feedback. Each point tests one V across all five fleet sizes and 30 seeds.',10.5)
    put(52,768,'Selection and evaluation use the same runs. These are candidate settings for a 300-round horizon. Backlog can persist at the end.',10.5)
    pdf.savefig(fig)
    plt.close(fig)


def fleets_page(fleet, pdf):
    fig,axes = plt.subplots(1,2,figsize=(12,7))
    fig.subplots_adjust(left=.075,right=.97,top=.75,bottom=.22,wspace=.22)
    fig.text(.055,.91,'Incremental energy   /   Choosing V by fleet size',fontsize=20,weight='bold',color='#15354d')
    fig.text(.055,.845,'Each label gives the tested V with the highest assignment rate among settings that passed all 30 seeds at that fleet size.',fontsize=11)
    for ax,scenario in zip(axes,['Yolo-low','Whisper-low']):
        t = fleet[(fleet.scenario==scenario)&(fleet['mode']=='incremental')]
        g = select(t,GROUP+['K'])
        if not g.all_pass.all():
            raise ValueError('Missing passing fleet choice')
        ax.plot(g.K,g.acceptance_pct,'o-',color='#07685f',lw=2)
        for r in g.itertuples():
            ax.annotate(f'V = {r.V:g}',(r.K,r.acceptance_pct),xytext=(0,12),textcoords='offset points',ha='center',size=10)
        ax.set(xlim=(2.55,7.45),ylim=(0,115),xticks=range(3,8),xlabel='Machines',ylabel='Mean acceptance (%)')
        ax.set_title(scenario.split('-')[0].replace('Yolo','YOLO'),weight='bold')
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig.text(.055,.10,'These settings were selected on the same seeds used for evaluation. Gross energy had no setting that passed all seeds at any fleet size.',size=10)
    pdf.savefig(fig)
    plt.close(fig)


def plot(table,path,fleet):
    with PdfPages(path) as pdf:
        overview(table,pdf)
        fleets_page(fleet,pdf)
        for scenario,label in [('Yolo-low','YOLO   /   1,000'),('Whisper-low','Whisper   /   100')]:
            t = table[table.scenario==scenario]
            fig,axes = plt.subplots(3,2,figsize=(12,10),sharex=True)
            fig.subplots_adjust(left=.085,right=.97,top=.855,bottom=.15,hspace=.46,wspace=.22)
            fig.text(.055,.949,'STOP    /    '+label+' arrivals per second at most',fontsize=19,weight='bold',color='#15354d')
            fig.text(.055,.91,'Each point covers 30 seeds × 5 fleet sizes. Shaded markers show V = 5. The horizontal dashed lines mark targets.',fontsize=11)
            for ax,(col,title,limit) in zip(axes.flat,[
                ('accepted_per_s','Mean assigned demands per second',None),
                ('all_ok','Runs meeting all three targets',150),
                ('max_carbon_pct','Highest machine carbon average (% of budget)',100),
                ('max_delay_pct','Highest machine response average (% of budget)',100),
                ('min_margin_pp','Lowest score margin (percentage points)',0),
                ('mean_final_backlog_s','Mean final backlog on busiest machine (s)',None)]):
                for mode,color in COLORS.items():
                    g = t[t['mode']==mode]
                    ax.semilogx(g.V,g[col],color=color,marker='o',ms=4,label=mode.capitalize())
                    ax.scatter([5],g.loc[g.V==5,col],s=165,color=color,alpha=.22)
                if limit is not None:
                    ax.axhline(limit,color='#424750',lw=1,ls='--')
                ax.set_title(title,loc='left',size=11,weight='bold')
                ax.spines[['right','top']].set_visible(False)
                ax.grid(axis='y',alpha=.18)
                ax.tick_params(labelsize=9)
            axes[0,1].set_ylim(-5,160)
            for ax in axes[-1]:
                ax.set_xlabel('V  (log scale)')
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.975,.969),ncol=2,frameon=False)
            fig.text(.055,.065,'Carbon and response use the worst 300-round machine mean across runs. Score weights each assigned demand equally.',fontsize=10)
            fig.text(.055,.04,'A larger V rewards assignment. A pass at every tested seed and fleet size gives no guarantee for future workloads.',fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('inputs',type=Path,nargs='+')
    args = parser.parse_args()
    a = validate(args.inputs)
    args.out.mkdir(parents=True,exist_ok=True)
    a.to_csv(args.out/'runs.csv',index=False)
    for keys,name in [(GROUP+['K'],'fleet'),(GROUP,'summary')]:
        table = summary(a,keys)
        table.to_csv(args.out/f'{name}.csv',index=False)
        best = select(table,keys)
        best.to_csv(args.out/f'{name}-best.csv',index=False)
    print(best.to_string(index=False))
    print(len(a),'runs,',a.fallbacks.sum(),'fallbacks')
    plot(table,args.out/'sweep.pdf',summary(a,GROUP+['K']))


if __name__ == '__main__':
    main()
