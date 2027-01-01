"""Reproduce the two fixed-V choices and compare paired runs with V=5."""
from pathlib import Path
import csv
import json
import pandas as pd
from paper_plots import (plt, get_data, panel, METRICS, LABELS, COLORS,
                         MODES, Patch, Line2D, PdfPages)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'experiments/analytical'
OUT = BASE/'fixed-v'
KEY = ['scenario','mode','seed','K']
CHECKS = ['carbon_ok','delay_ok','performance_ok']
SEEDS = range(30)


def collect():
    data, cases, frames = {}, {}, []
    for model,v,prior in [('Yolo','0.25','image'),('Whisper','4900','fine-w')]:
        root = ROOT/f'results-fixed-{model.lower()}'
        label = model+'-low'
        case, = json.loads((root/'scenarios.json').read_bytes())
        assert case in json.loads((ROOT/'experiments/thresholds/scenarios.json').read_bytes())
        cases[label] = dict(case,V=float(v))
        df = pd.read_csv(root/'runs.csv')
        prev = pd.read_csv(ROOT/f'results-low-v-{prior}/runs.csv')
        cols = [c for c in df.columns if c!='max_solver_s']
        pd.testing.assert_frame_equal(df[cols],prev.loc[prev.V==float(v),cols].reset_index(drop=True),
                                      check_dtype=False,check_exact=True)
        assert len(df)==300 and set(df.scenario)=={label}
        for seed in SEEDS:
            for name in ['profiles.json','countries.json']:
                rel = Path(f'seed-{seed}')/name
                assert json.loads((root/rel).read_bytes())==json.loads((ROOT/'results-analytical-30'/rel).read_bytes())
        with (root/'runs.csv').open() as stream:
            for r in csv.DictReader(stream):
                k,seed,mode = int(r['K']),int(r['seed']),r['mode']
                folder = root/f'seed-{seed}'/label/mode/f'V-{v}'/f'K-{k}'
                cfg = json.loads((folder/'config.json').read_bytes())
                assert cfg['dispatch_estimator']=='analytical' and cfg['timing']=='window_s/repetitions'
                assert cfg['min_demands_per_round']==case['min_arrivals']
                data[label,mode,k,seed] = get_data(folder,r,cases[label])
        frames.append(df)
    assert set(data)=={(s,m,k,i) for s in cases for m in MODES for k in range(3,8) for i in SEEDS}
    a = pd.concat(frames).set_index(KEY).sort_index()
    b = pd.read_csv(BASE/'30-seeds/runs.csv').set_index(KEY).loc[a.index]
    assert (b.V==5).all()
    same = ['arrivals','target','C_avg','R_avg']
    pd.testing.assert_frame_equal(a[same],b[same],check_exact=True)
    for frame in (a,b):
        frame['passed'] = frame[CHECKS].all(axis=1)
        frame['assigned_s'] = frame.served/300
    a.to_csv(OUT/'runs.csv')
    a['acceptance_v5'] = b.acceptance_pct
    a['passed_v5'] = b.passed
    a['change_pp'] = a.acceptance_pct-b.acceptance_pct
    a['carbon_pct'] = 100*a.worst_mean_carbon/a.C_avg
    a['delay_pct'] = 100*a.worst_mean_delay/a.R_avg
    a['margin_pp'] = a.score-a.target
    for keys,name in [(['scenario','mode','K'],'fleet'),(['scenario','mode'],'summary')]:
        summary = a.groupby(keys).agg(V=('V','first'),runs=('V','size'),acceptance_v5=('acceptance_v5','mean'),
            acceptance=('acceptance_pct','mean'),change_pp=('change_pp','mean'),assigned_s=('assigned_s','mean'),
            passed_v5=('passed_v5','sum'),passed=('passed','sum'),carbon=('carbon_ok','sum'),
            delay=('delay_ok','sum'),score=('performance_ok','sum'),max_carbon=('carbon_pct','max'),
            max_delay=('delay_pct','max'),min_margin=('margin_pp','min'),final_s=('max_final_backlog_s','mean'))
        summary.to_csv(OUT/f'{name}.csv')
    pd.DataFrame([dict(scenario=s,mode=m,K=k,seed=i,**values)
                  for (s,m,k,i),values in data.items()]).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'scenarios.json').write_text(json.dumps(list(cases.values()),indent=2)+'\n')
    print(summary.to_string())
    return cases,data,summary


def overview(pdf,summary):
    fig = plt.figure(figsize=(12,8))
    def put(x,y,msg,size=11,bold=False,teal=False,right=False):
        fig.text(x/1200,1-y/800,msg,fontsize=size,weight='bold' if bold else 'normal',
                 color='#006a67' if teal else '#17344b',ha='right' if right else 'left')
    put(50,53,'STOP    /    ANALYTICAL DISPATCH                                      30 SEEDS    •    3–7 MACHINES    •    300 ONE-SECOND ROUNDS',10,True,True)
    put(50,109,'Fixed acceptance weights across fleet sizes',23,True)
    put(50,153,'All 300 incremental runs met the three targets. In gross mode, carbon was the main constraint.',14,True,True)
    put(50,192,'Each row compares 150 paired runs. The pass count requires the score target and both budgets on every machine.',11)
    def row(y,values,heading=False):
        for i,(x,val) in enumerate(zip([50,181,380,527,653,780,916,1030,1145],values)):
            put(x,y,val,10.5,heading or i in (0,4,8),heading,i>=2)
    row(249,['Workload','Energy','V','V = 5 rate','New rate','Δ (pp)','Assigned/s','V = 5 pass','New pass'],True)
    for i,((s,m),r) in enumerate(summary.sort_index(ascending=[False,True]).iterrows()):
        row(288+i*40,[s.split('-')[0].replace('Yolo','YOLO'),m.capitalize(),f'{r.V:g}',f'{r.acceptance_v5:.2f}%',
             f'{r.acceptance:.2f}%',f'{r.change_pp:+.2f}',f'{r.assigned_s:.2f}',f'{r.passed_v5:.0f}',f'{r.passed:.0f}'])
    put(50,467,'Rate is the mean percentage of arrivals assigned. Assigned work can remain queued at the end of the simulation.',10)
    put(50,523,'Which targets limited acceptance?',14,True,True)
    put(50,561,'YOLO at V = 0.25 met the response budget in 149 gross runs and the carbon budget in 34. All 150 met the score target.',11)
    put(50,593,'Whisper at V = 4,900 met the response and score targets in every gross run. Only 43 met the carbon budget.',11)
    put(50,625,'In incremental mode, Whisper’s smallest score margin was 0.040 percentage points. YOLO’s was 0.603 points.',11)
    put(50,688,'We selected V using incremental energy and kept it unchanged for gross energy. Gross counts GPU and CPU package energy.',10)
    put(50,717,'Incremental subtracts idle energy. The rerun uses the same seeds and placements as the sweep. It checks reproducibility.',10)
    put(50,746,'All 600 reruns reproduced the sweep metrics exactly, excluding solver timing. Time averages include idle rounds.',10)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cases,data,summary = collect()
    handles = [Patch(color=COLORS[m],label=m.capitalize()) for m in MODES]
    with PdfPages(OUT/'STOP-results.pdf') as pdf:
        overview(pdf,summary)
        fig,axes = plt.subplots(2,5,figsize=(17,8.5))
        fig.subplots_adjust(left=.06,right=.985,top=.81,bottom=.13,wspace=.55,hspace=.78)
        fig.text(.055,.923,'STOP    /    Fixed V with measured feedback',size=18,weight='bold')
        target = Line2D([],[],color='black',linestyle=':',label='Target')
        fig.legend(handles=handles+[target],loc='upper right',bbox_to_anchor=(.99,.96),ncols=3,frameon=False)
        for i,(scenario,case) in enumerate(cases.items()):
            title = (f"{case['model'].replace('Yolo','YOLO')}     •     Amax = {case['max_arrivals']:,}     •     "
                     f"V = {case['V']:,g}     •     C = {case['C_avg']:.5f} gCO₂e/s     •     "
                     f"R = {case['R_avg']:.3f} s     •     P = {case['P_avg']:.2f}%")
            fig.text(.06,axes[i,0].get_position().y1+.032,title,weight='bold',size=12)
            for ax,metric,label in zip(axes[i],METRICS,LABELS):
                panel(ax,data,SEEDS,scenario,case,metric,label)
        fig.text(.06,.018,'Boxes summarize 30 seeds. Queue, carbon and response are fleet means. Budget checks use the highest machine mean. Score weights each assigned demand equally.')
        fig.savefig(OUT/'figures.png',dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
        fig,axes = plt.subplots(1,2,figsize=(10,4.6))
        fig.subplots_adjust(top=.71,bottom=.24,wspace=.32,left=.10,right=.98)
        fig.text(.05,.89,'STOP execution time',size=15,weight='bold')
        fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.97),ncols=2,frameon=False)
        for ax,(scenario,case) in zip(axes,cases.items()):
            panel(ax,data,SEEDS,scenario,case,'elapsed_time','Elapsed time (s)')
            ax.set_title(f"{case['model'].replace('Yolo','YOLO')}   ·   Amax = {case['max_arrivals']:,}   ·   V = {case['V']:,g}")
        fig.text(.05,.05,'Mean solver time over 300 rounds per run. The simulation used 24 concurrent workers. Inference and network time are excluded.',size=10)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == '__main__':
    main()
