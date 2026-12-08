"""Reproduce CPU tables/plots from immutable local measurements."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cpu_experiment import TRAIN,TEST

ROOT=Path('cpu_results_final')

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    runs=[json.loads((ROOT/f'trial-{i}.json').read_text()) for i in range(3)]
    measurements=[r for run in runs for r in run['measurements']]
    comparisons=[r for run in runs for r in run['comparisons']]
    csvrows=[]
    for r in measurements:
        row={k:v for k,v in r.items() if k not in ('shape','samples_us')}
        row.update(zip('MNK',r['shape']))
        row.update(precision='fp32',source='measured',device=runs[0]['hardware']['model'],
                   compiler=runs[0]['build']['compiler'].splitlines()[0],
                   flags=' '.join(runs[0]['build']['commands'][0][1:6]),
                   samples_us=';'.join(map(str,r['samples_us'])))
        csvrows.append(row)
    write_csv(ROOT/'measurements.csv',csvrows)
    csvrows=[]
    for r in comparisons:
        row={k:v for k,v in r.items() if k not in ('shape','trials')}
        row.update(zip('MNK',r['shape']));csvrows.append(row)
    write_csv(ROOT/'comparison.csv',csvrows)
    rng=np.random.default_rng(43);summary=[]
    for policy in ('fixed','heuristic','random','exhaustive'):
        rs=[r for r in comparisons if r['policy'].split('-')[0]==policy]
        logs=[np.mean([math.log(r['speedup']) for r in rs if tuple(r['shape'])==s]) for s in TEST]
        ci=np.percentile(np.exp(rng.choice(logs,(10000,len(logs))).mean(axis=1)),[2.5,97.5]).tolist()
        summary.append(dict(policy=policy,candidates=rs[0]['candidates'],speedup=float(np.exp(np.mean(logs))),
            ci95=ci,tuning_ms=median(r['tuning_ms'] for r in rs),
            tuning_iqr_ms=np.percentile([r['tuning_ms'] for r in rs],[25,75]).tolist(),
            regret_pct=median(r['regret_pct'] for r in rs)))
    shapes=[]
    for shape in TRAIN+TEST:
        rs=[r for r in measurements if tuple(r['shape'])==shape]
        byid={cid:median(r['latency_us'] for r in rs if r['id']==cid) for cid in {r['id'] for r in rs}}
        custom=min((cid for cid in byid if cid.startswith('B')),key=byid.get)
        torchid=min((cid for cid in byid if cid.startswith('PT')),key=byid.get)
        single=min((cid for cid in byid if cid.startswith('B') and cid.endswith('T1')),key=byid.get)
        shapes.append(dict(shape=shape,split='train' if shape in TRAIN else 'test',selected=custom,
            custom_us=byid[custom],torch_config=torchid,torch_us=byid[torchid],naive_us=byid['naive'],
            single_us=byid[single],speedup_vs_naive=byid['naive']/byid[custom],
            speedup_vs_torch=byid[torchid]/byid[custom],by_config_us=byid))
    result=dict(hardware=runs[0]['hardware'],policies=summary,shapes=shapes,
                comparisons=[{k:v for k,v in r.items() if k!='trials'} for r in comparisons],
                training_shapes=TRAIN,test_shapes=TEST,trials=3,
                build_ms=runs[0]['build']['build_ms'],predictor='nearest-shape heuristic; RF deferred')
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for p in summary:
        rs=[r for r in comparisons if r['policy'].split('-')[0]==p['policy']]
        vals=[median(r['speedup'] for r in rs if tuple(r['shape'])==s) for s in TEST]
        axes[0].plot(range(len(TEST)),vals,'o-',label=p['policy'])
        axes[1].scatter([p['policy']]*len(rs),[r['tuning_ms'] for r in rs],alpha=.4,s=10)
    axes[0].axhline(1,c='gray',ls='--');axes[0].legend(frameon=False,fontsize=8)
    axes[0].set_xticks(range(len(TEST)),['x'.join(map(str,s)) for s in TEST],rotation=45,ha='right')
    axes[0].set_ylabel('Execution speedup vs CPU B64T1')
    axes[1].set_ylabel('Actual tuning wall time (ms)');axes[1].tick_params(axis='x',rotation=25)
    for ext in ('png','pdf'):fig.savefig(ROOT/f'tuning.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for tile in (16,32,64,128):
        vals=[np.exp(np.mean([np.log(s['by_config_us'][f'B{tile}T1']/s['by_config_us'][f'B{tile}T{t}']) for s in shapes])) for t in (1,2,4,8)]
        axes[0].plot([1,2,4,8],vals,'o-',label=f'tile {tile}')
    axes[0].set(xlabel='CPU threads',ylabel='Geometric speedup vs same tile, 1 thread');axes[0].legend()
    axes[1].plot(range(14),[s['custom_us'] for s in shapes],'o-',label='Best custom (descriptive)')
    axes[1].plot(range(14),[s['torch_us'] for s in shapes],'o-',label='Best PyTorch threads (descriptive)')
    axes[1].set_yscale('log');axes[1].set_ylabel('CPU FP32 median latency (us)')
    axes[1].set_xticks(range(14),['x'.join(map(str,s['shape'])) for s in shapes],rotation=65,ha='right',fontsize=7);axes[1].legend(fontsize=8)
    for ext in ('png','pdf'):fig.savefig(ROOT/f'kernels.{ext}',dpi=220)
    plt.close(fig)
    gpu=json.loads(Path('robust_results/summary.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,items,title in [(axes[0],summary,'CPU FP32 / CPU B64T1'),(axes[1],gpu['gemm'],'GPU FP16 / GPU C04')]:
        for i,r in enumerate(items):
            ax.errorbar(i,r['speedup'],yerr=[[r['speedup']-r['ci95'][0]],[r['ci95'][1]-r['speedup']]],fmt='o',capsize=4)
        ax.axhline(1,c='gray',ls='--');ax.set_xticks(range(4),[r.get('policy') for r in items],rotation=25)
        ax.set_title(title);ax.set_ylabel('Within-study execution speedup')
    fig.suptitle('Separate workloads and precisions; NOT CPU/GPU speed ratios')
    for ext in ('png','pdf'):fig.savefig(ROOT/f'architectures.{ext}',dpi=220)
    plt.close(fig)
    lines=['# CPU FP32 backend: measured results','',
        f"Hardware: **{runs[0]['hardware']['model']}**. WSL exposes {runs[0]['hardware']['logical_cpus']} logical CPUs. Runtime ISA mask is 7 (AVX2, FMA, AVX512F); the build uses AVX2/FMA, not AVX-512 intrinsics.",'',
        '## Implementation and protocol','',
        'Standalone C++ naive i-j-k reference and cache-blocked i-k-j kernel, OpenMP over independent output tiles, and compiler SIMD over contiguous columns. Tiles 16/32/64/128; threads 1/2/4/8. Output zeroing is inside kernel timing. No packing or hand-written register microkernel. GCC vectorization report confirms 32-byte vectors. Build flags: `-O3 -std=c++17 -march=x86-64-v3 -fopenmp -ffp-contract=fast`; no fast-math. Compile commands, compiler version, source hash, PyTorch build and hardware are saved in each raw trial. Build time is separate from tuning.',
        '', 'Three process trials cover eight training and six entirely disjoint test shapes. Seeded contiguous FP32 inputs are shared with PyTorch. Every configuration passes PyTorch FP64-reference checks with atol=5e-4 and rtol=1e-4 before timing. NaN-filled outputs detect incomplete writes. Two extra warm-ups precede a pilot; seven batches target at least 5 ms each (maximum 64 calls). Native steady-clock timing excludes Python/ctypes dispatch; PyTorch timing includes Python dispatch and uses preallocated output. Those paths are not perfectly overhead-equivalent. Allocation, input generation and FP64 reference calculation are outside kernel times.',
        '', 'Thread settings: OMP_PROC_BIND=false, OMP_PLACES=cores (binding disabled), OMP_WAIT_POLICY=PASSIVE, MKL_DYNAMIC=FALSE; PyTorch intra-op threads match each requested count, inter-op threads=1. Dynamic OpenMP teams are disabled. CPU scheduling, boost, thermals and Windows activity remain uncontrolled. A brief unified-interface CPU/GPU smoke run overlapped the first final trial; this is a potential disturbance, not a controlled idle-machine experiment.',
        '', 'Eight training shapes are too few to support a meaningful RF claim here. The reproducible prediction baseline averages log latencies over the three nearest training shapes in log2(M,N,K). Configuration identities encode tile and thread settings. Test timing never ranks candidates. The six-shape test set is not used to choose hyperparameters. CPU RF training is deferred; the existing GPU forest remains unchanged.',
        '', 'Each policy performs its own correctness, warm-up and measurement. Fixed evaluates B64T1; heuristic and each of three seeded random policies evaluate 3; exhaustive evaluates 16. Subsequent full sweeps independently score frozen choices. Ranking and complete selection wall times are separately recorded. Selection time includes validation and profiling overhead. Model collection, compilation and tensor setup are excluded and are not recovered by merely reducing online candidates.',
        '', '## Held-out tuning','',
        '| Policy | Candidates | Geometric speedup vs B64T1 | 95% shape-bootstrap interval | Median tuning ms | Median regret % |',
        '| --- | ---: | ---: | --- | ---: | ---: |']
    for r in summary:lines.append(f"| {r['policy']} | {r['candidates']} | {r['speedup']:.3f} | {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | {r['tuning_ms']:.2f} | {r['regret_pct']:.2f} |")
    lines += ['', 'Bootstrap resamples entire test shapes (10,000 samples), after averaging log ratios within shape across trials/seeds. Only six shapes and three trials limit certainty. Independent retiming can give exhaustive positive regret. Candidate reduction (3 vs 16 = 81.25%) is distinct from elapsed time. No inference of RF superiority is possible because CPU RF was not trained.',
        '', '## Kernel performance','', '| M x N x K | Best custom | Custom us | Best PyTorch threads | PyTorch us | PyTorch/custom ratio |','| --- | --- | ---: | --- | ---: | ---: |']
    for s in shapes:lines.append(f"| {'x'.join(map(str,s['shape']))} | {s['selected']} | {s['custom_us']:.2f} | {s['torch_config']} | {s['torch_us']:.2f} | {s['speedup_vs_torch']:.3f} |")
    naive_single=float(np.exp(np.mean([np.log(s['naive_us']/s['single_us']) for s in shapes])))
    thread_gain=float(np.exp(np.mean([np.log(s['by_config_us']['B64T1']/s['by_config_us']['B64T8']) for s in shapes])))
    torch_wins=sum(s['torch_us']<s['custom_us'] for s in shapes)
    lines += ['', f'Changing from naive access to the best single-thread blocked/SIMD configuration gives a descriptive geometric speedup of {naive_single:.2f}x across these shapes. This combines loop order, blocking and vectorization; it does not isolate each technique. At fixed tile 64, eight versus one thread gives {thread_gain:.2f}x. Tile/thread winners depend on shape; the smallest square favors one thread. PyTorch is faster than the best custom configuration on {torch_wins}/{len(shapes)} shapes.',
        '', 'The heuristic finds useful configurations with fewer evaluations than exhaustive and improves over the deliberately single-thread fixed baseline. Random-3 achieves similar aggregate quality; these data do not establish that workload prediction beats equal-budget random search. The large retiming regret and spread show timing instability. An RF claim requires more training shapes and further validation.',
        '', 'These descriptive winners are selected from medians of three trials and have selection bias; the held-out policy table above uses independent retiming. The ratio is >1 only where custom CPU beats PyTorch CPU at the same precision. All raw per-trial medians, quartiles, samples, GFLOPS and correctness errors are retained.',
        '', '## Artifacts and limitations','',
        '[CPU CSV](cpu_results_final/measurements.csv) · [Tuning CSV](cpu_results_final/comparison.csv) · [Kernel plots](cpu_results_final/kernels.png) · [Tuning plots](cpu_results_final/tuning.png) · [Separate architecture panels](cpu_results_final/architectures.png). Vector PDFs share the same filenames.',
        '', 'GPU FP16 and CPU FP32 have different precisions, workload sets and timing protocols. Combined graphs normalize each architecture to its own baseline and make no cross-device speed claim. Device-resident GPU timings exclude host-device transfers. The unified CLI validates both targets; CPU tuning parameters never become GPU parameters.',
        '', 'An initial affinity-bound pilot offered only 1/2 threads; it is retained in cpu_results and excluded from this report. Final data are only cpu_results_final. No historical GPU or CPU measurement files were overwritten. SHA-256 manifest checks verify preservation. New CPU raw files are immutable on rerun.',
        '', 'This educational backend lacks BLAS packing and sophisticated register blocking. Observed wins over naive code are not evidence of beating optimized BLAS. No CPU neural-network backend, ARM support, energy evaluation, bare-metal Windows build or other processor validation is claimed.']
    Path('CPU_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
