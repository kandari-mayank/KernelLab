"""Aggregate independent trials without treating inner timing samples as replicates."""
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('robust_results')
POLICIES=['fixed','forest','random','exhaustive']
def read(kind):
    return [json.loads((ROOT/f'{kind}-{i}.json').read_text()) for i in range(3)]
def interval(values):
    return [float(x) for x in np.percentile(values,[25,50,75])]
def main():
    gemm=read('gemm')
    shapes=sorted(tuple(c['shape']) for c in gemm[0]['cases'])
    assert len(shapes)==16 and len(set(shapes))==16
    rows=[]
    for run in gemm:
        assert sorted(tuple(c['shape']) for c in run['cases'])==shapes
        for c in run['cases']:
            assert len(c['score_us'])==12
            for r in c['policies']:
                rows.append(dict(trial=run['trial'],shape='x'.join(map(str,c['shape'])),
                    policy=r['policy'],selected=r['selected'],candidates=r['candidates'],
                    latency_us=r['score_us'],speedup=r['speedup'],regret_pct=r['regret_pct'],
                    tuning_ms=r['tuning_ms'],shared_first_launch_ms=sum(c['first_launch_ms'].values())))
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    rng=np.random.default_rng(43)
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for p,color in zip(POLICIES,['#777777','#007C83','#8765A5','#CB7A25']):
        chosen=[r for r in rows if r['policy'].split('-')[0]==p]
        # Equal weight per shape; random seeds and trials remain within each shape.
        means=np.array([np.mean([np.log(r['speedup']) for r in chosen if r['shape']=='x'.join(map(str,s))]) for s in shapes])
        boots=np.exp(rng.choice(means,(10000,len(means)),replace=True).mean(axis=1))
        ci=np.percentile(boots,[2.5,97.5])
        item=dict(policy=p,speedup=float(np.exp(means.mean())),ci95=ci.tolist(),
                  tuning_ms=interval([r['tuning_ms'] for r in chosen]),
                  regret_pct=interval([r['regret_pct'] for r in chosen]))
        summary.append(item)
        vals=[median([r['speedup'] for r in chosen if r['shape']=='x'.join(map(str,s))]) for s in shapes]
        axes[0].plot(range(16),vals,'o-',label=p,color=color,lw=1,ms=4)
        times=[r['tuning_ms'] for r in chosen]
        axes[1].boxplot(times,positions=[POLICIES.index(p)],widths=.5,showfliers=False,
                        patch_artist=True,boxprops=dict(facecolor=color,alpha=.7))
    axes[0].axhline(1,color='black',ls='--',lw=.8)
    axes[0].set_ylabel('Execution speedup vs fixed C04')
    axes[0].set_xticks(range(16),[' × '.join(map(str,s)) for s in shapes],rotation=55,ha='right',fontsize=8)
    axes[0].legend(ncol=4,frameon=False)
    axes[1].set_xticks(range(4),POLICIES)
    axes[1].set_ylabel('Warm-cache tuning wall time (ms)')
    for ax in axes: ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'): fig.savefig(ROOT/f'tuning.{ext}',dpi=220)
    plt.close(fig)
    inference=[]
    for batch in (32,128):
        cases=[next(c for c in r['cases'] if c['batch']==batch) for r in read('inference')]
        for backend in ('eager','compiled','kernellab','preallocated','graph'):
            medians=[median(c['wall_us'][backend]) for c in cases]
            advantages=[median(c['wall_us']['eager'])-median(c['wall_us'][backend]) for c in cases]
            breaks=[max(0,c['cold_ms'][backend]-c['cold_ms']['eager'])*1000/a if a>0 else None
                    for c,a in zip(cases,advantages)]
            inference.append(dict(batch=batch,backend=backend,
                warm_us=interval(medians),trial_medians_us=medians,
                device_us=interval([c['device_us'][backend] for c in cases]),
                cold_ms=interval([c['cold_ms'][backend] for c in cases]),
                enqueue_us=interval([median(c['enqueue_us'][backend]) for c in cases]),
                break_even_calls=breaks))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,batch in zip(axes,(32,128)):
        rs=[r for r in inference if r['batch']==batch]
        for i,r in enumerate(rs):
            ax.scatter([i]*3,r['trial_medians_us'],color='#007C83',s=24)
            ax.plot([i-.2,i+.2],[r['warm_us'][1]]*2,color='black')
        ax.set_xticks(range(5),[r['backend'] for r in rs],rotation=30,ha='right')
        ax.set_ylabel('Warm synchronized forward (µs)')
        ax.set_title(f'Batch {batch} · three independent processes')
        ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'): fig.savefig(ROOT/f'inference.{ext}',dpi=220)
    plt.close(fig)
    result=dict(gemm=summary,inference=inference,shapes=shapes,
                sync_floor_us=[median(c['empty_sync_us']) for r in read('inference') for c in r['cases']])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
