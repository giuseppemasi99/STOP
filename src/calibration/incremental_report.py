"""Compare complete incremental candidates with the previously selected fixed weights."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from incremental_check import GRID, ROOT
CHECKS = ["carbon_ok", "delay_ok", "performance_ok"]

KEY = ['scenario','K','seed']



def check(folder):
    old = pd.concat([pd.read_csv(ROOT/f'results-fixed-{model}/runs.csv',float_precision='round_trip')
                     for model in ('yolo','whisper')]).query("mode=='incremental'").copy()
    old['assigned_s']=old.served/300
    new = pd.read_csv(folder/'runs.csv',float_precision='round_trip')
    assert set(new['mode'])=={'incremental'}
    assert not new.duplicated(KEY+['V']).any()
    assert set(zip(new.scenario,new.V))=={(s+'-low',v) for s,values in GRID.items() for v in values}
    for (s,v),g in new.groupby(['scenario','V']):
        ref = old[old.scenario==s]
        cols = ['arrivals','target','C_avg','R_avg']
        if not g.loc[g.K==3,CHECKS].all().all():
            ref = ref[ref.K==3]
        pd.testing.assert_frame_equal(g.set_index(KEY)[cols].sort_index(),
                                      ref.set_index(KEY)[cols].sort_index(),check_exact=True)
    for seed in range(30):
        for name in ['profiles.json','countries.json']:
            rel = Path(f'seed-{seed}')/name
            assert (folder/rel).read_bytes()==(ROOT/'results-low-v-main'/rel).read_bytes()
    a = pd.concat([old[new.columns],new],ignore_index=True)
    a['all_ok']=a[CHECKS].all(axis=1)
    a['carbon_pct']=100*a.worst_mean_carbon/a.C_avg
    a['delay_pct']=100*a.worst_mean_delay/a.R_avg
    a['score_margin_pp']=a.score-a.target
    a['accepted_per_s']=a.served/300
    return a,old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    a,old = check(args.folder)
    args.out.mkdir(exist_ok=True,parents=True)
    a.to_csv(args.out/'runs.csv',index=False)
    stats = a.groupby(['scenario','V'],as_index=False).agg(
        runs=('K','size'),passed=('all_ok','sum'),carbon_pass=('carbon_ok','sum'),
        delay_pass=('delay_ok','sum'),score_pass=('performance_ok','sum'),
        peak_carbon_pct=('carbon_pct','max'),peak_delay_pct=('delay_pct','max'),
        min_margin_pp=('score_margin_pp','min'),accepted_per_s=('accepted_per_s','mean'),
        acceptance_pct=('acceptance_pct','mean'),final_s=('max_final_backlog_s','mean'))
    stats.loc[stats.runs<150,['accepted_per_s','acceptance_pct','final_s']]=float('nan')
    stats.to_csv(args.out/'candidates.csv',index=False)
    best = stats[stats.passed==150].sort_values('accepted_per_s',ascending=False).drop_duplicates('scenario')
    print(stats[stats.runs==150].to_string(index=False))
    chosen = a.merge(best[['scenario','V']])
    compare = chosen.merge(old[KEY+['V','acceptance_pct','assigned_s']],on=KEY,
                           suffixes=('','_prior'),validate='one_to_one')
    compare['change_pp']=compare.acceptance_pct-compare.acceptance_pct_prior
    compare['change_s']=compare.accepted_per_s-compare.assigned_s
    compare.to_csv(args.out/'paired.csv',index=False)
    fleet = compare.groupby(['scenario','K']).agg(V=('V','first'),prior=('V_prior','first'),
            acceptance=('acceptance_pct','mean'),prior_pct=('acceptance_pct_prior','mean'),
            gain_pp=('change_pp','mean'),gain_per_s=('change_s','mean'),carbon=('carbon_pct','max'),
            delay=('delay_pct','max'),margin=('score_margin_pp','min'),final_s=('max_final_backlog_s','mean'))
    fleet.to_csv(args.out/'fleet.csv')
    print(fleet.round(4).to_string())
    fig,axes = plt.subplots(2,3,figsize=(14,8))
    fig.subplots_adjust(left=.07,right=.97,bottom=.17,top=.79,hspace=.6,wspace=.31)
    fig.text(.055,.923,'STOP    /    Incremental energy and throughput',size=20,weight='bold',color='#17354b')
    fig.text(.055,.875,'One fixed V per workload across all fleet sizes. Every selected setting passed all three constraints in all 150 runs.',size=12)
    for i,sc in enumerate(['Yolo-low','Whisper-low']):
        b=fleet.loc[sc]
        label=sc.split('-')[0].replace('Yolo','YOLO')
        for j,(metric,title) in enumerate([('gain_pp','Change in acceptance (pp)'),('delay','Response budget used (%)'),('carbon','Carbon budget used (%)')]):
            ax=axes[i,j]
            ax.set_title(f'{label}   /   {title}',loc='left',size=11,weight='bold')
            ax.spines[['right','top']].set_visible(False)
            ax.set_xticks(range(3,8))
            ax.grid(axis='y',alpha=.15)
            ax.set_xlabel('Machines')
            if j==0:
                ax.bar(b.index,b[metric],color='#147d78',width=.6)
                ax.axhline(0,color='#17354b',lw=.8)
                ax.set_xlabel(f"Machines     •     V from {b.prior.iloc[0]:g} to {b.V.iloc[0]:g}")
            else:
                ax.plot(b.index,b[metric],color='#185685',marker='o',lw=2)
                ax.axhline(100,color='#aa431d',ls='--',lw=1.5)
                ax.set_ylim(min(65,b[metric].min()-5),103)
    fig.text(.055,.075,'Bars show mean changes across 30 paired seeds. Each budget point shows the highest 300-round machine average across those seeds.',size=11)
    fig.text(.055,.038,'Dashed lines mark the limits. Acceptance counts assignments. Work can remain queued at the end of the run.',size=11)
    fig.savefig(args.out/'headroom.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
