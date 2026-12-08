"""Derive final evaluation and provenance without rerunning or altering experiments."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'final_results'

def read(path):return json.loads((ROOT/path).read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def historical_hashes():
    paths=[ROOT/p for p in ('measurements.csv','comparison.csv','comparison.png','cpu_measurements.csv','quick_benchmark.log')]
    for folder in ('inference_results','robust_results','cpu_results','cpu_results_final'):
        paths.extend(p for p in (ROOT/folder).glob('*') if p.is_file())
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(paths)}

def preserve():
    OUT.mkdir(exist_ok=True)
    path=OUT/'historical_hashes.json';current=historical_hashes()
    if path.exists():
        if json.loads(path.read_text())!=current:raise ValueError('Historical artifact changed or missing')
    else:path.write_text(json.dumps(current,indent=2))

def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired_ratio(rows,predicted):
    # Compare log-latencies within each trial/shape, averaging random seeds first.
    by_shape={}
    for shape in sorted({tuple(r['shape']) for r in rows}):
        effects=[]
        for trial in range(3):
            rs=[r for r in rows if tuple(r['shape'])==shape and r['trial']==trial]
            pred=next(r['latency_us'] for r in rs if r['policy']==predicted)
            random_logs=[math.log(r['latency_us']/pred) for r in rs if r['policy'].startswith('random-')]
            assert len(random_logs)==3
            effects.append(float(np.mean(random_logs)))
        by_shape['x'.join(map(str,shape))]=float(np.mean(effects))
    logs=list(by_shape.values());rng=np.random.default_rng(43)
    boots=np.exp(rng.choice(logs,(10000,len(logs))).mean(axis=1))
    return dict(random_over_predictive=float(np.exp(np.mean(logs))),ci95=np.percentile(boots,[2.5,97.5]).tolist(),
                shapes=len(logs),per_shape_log_ratios=by_shape)

def evaluate():
    preserve();kernels=[];policies=[]
    for trial in range(3):
        source=f'cpu_results_final/trial-{trial}.json';run=read(source)
        for r in run['measurements']:
            m,n,k=r['shape'];assert r['correct']
            kernels.append(dict(architecture='CPU',precision='fp32',trial=trial,M=m,N=n,K=k,
                configuration=r['id'],latency_us=r['latency_us'],gflops=2*m*n*k/r['latency_us']/1000,
                timing='native steady clock' if r['kind']!='torch' else 'Python perf_counter PyTorch',
                source=source,correctness='passed FP64 check'))
        for r in run['comparisons']:
            policies.append(dict(architecture='CPU',precision='fp32',trial=trial,shape=r['shape'],
                policy=r['policy'],selected=r['selected'],candidates=r['candidates'],latency_us=r['latency_us'],
                tuning_ms=r['tuning_ms'],ranking_ms=r['ranking_ms'],speedup=r['speedup'],source=source))
        source=f'robust_results/gemm-{trial}.json';run=read(source)
        for c in run['cases']:
            m,n,k=c['shape']
            for cid,us in c['score_us'].items():
                kernels.append(dict(architecture='NVIDIA',precision='fp16',trial=trial,M=m,N=n,K=k,
                    configuration=cid,latency_us=us,gflops=2*m*n*k/us/1000,
                    timing='CUDA event / 32-operation graph',source=source,correctness='precompile and candidate checks passed'))
            for r in c['policies']:
                policies.append(dict(architecture='NVIDIA',precision='fp16',trial=trial,shape=c['shape'],
                    policy=r['policy'],selected=r['selected'],candidates=r['candidates'],latency_us=r['score_us'],
                    tuning_ms=r['tuning_ms'],ranking_ms=None,speedup=r['speedup'],source=source))
    write_csv('kernel_execution.csv',kernels)
    write_csv('policy_trials.csv',[dict(r,shape='x'.join(map(str,r['shape']))) for r in policies])
    gpu=read('robust_results/summary.json');cpu=read('cpu_results_final/summary.json')
    summary=[]
    for arch,items in [('CPU',cpu['policies']),('NVIDIA',gpu['gemm'])]:
        exhaustive=next(r for r in items if r['policy']=='exhaustive')
        exhaustive_ms=exhaustive['tuning_ms'] if arch=='CPU' else exhaustive['tuning_ms'][1]
        total=16 if arch=='CPU' else 12
        for r in items:
            ms=r['tuning_ms'] if arch=='CPU' else r['tuning_ms'][1]
            count=r.get('candidates',1 if r['policy']=='fixed' else total if r['policy']=='exhaustive' else 3)
            summary.append(dict(architecture=arch,precision='fp32' if arch=='CPU' else 'fp16',
                policy=r['policy'],speedup=r['speedup'],ci95=r['ci95'],candidates=count,total=total,
                tuning_ms=ms,median_wall_reduction_pct=100*(1-ms/exhaustive_ms),
                candidate_reduction_pct=100*(1-count/total)))
    result=dict(policies=summary,gpuTrials=[r for r in policies if r['architecture']=='NVIDIA'],paired={arch:paired_ratio([r for r in policies if r['architecture']==arch],pred)
                for arch,pred in [('CPU','heuristic'),('NVIDIA','forest')]},inference=gpu['inference'],
                notes='Derived from historical measurements; no new benchmark. Wall reduction is a ratio of pooled medians, not a paired causal estimate.')
    if (OUT/'matched_graphs-2.json').exists():
        matched=[]
        for batch in (32,128):
            cases=[next(c for c in read(f'final_results/matched_graphs-{i}.json')['cases'] if c['batch']==batch) for i in range(3)]
            trial_us={name:[median(c['wall_us'][name]) for c in cases] for name in ('pytorch','kernellab')}
            matched.append(dict(batch=batch,trial_us=trial_us,median_us={k:median(v) for k,v in trial_us.items()},
                speedup_by_trial=[p/k for p,k in zip(trial_us['pytorch'],trial_us['kernellab'])]))
        result['matchedGraphs']=matched
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
        for ax,case in zip(axes,matched):
            for i,name in enumerate(('pytorch','kernellab')):
                ax.scatter([i]*3,case['trial_us'][name],s=30)
                ax.plot([i-.15,i+.15],[case['median_us'][name]]*2,c='black')
            ax.set_xticks([0,1],['PyTorch graph','KernelLab graph'])
            ax.set_title(f"Batch {case['batch']} · FP16")
            ax.set_ylabel('Synchronized replay (us)')
        for ext in ('png','pdf'):fig.savefig(OUT/f'matched_graphs.{ext}',dpi=220)
        plt.close(fig)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('paired','matchedGraphs') if k in result},indent=2))
    preserve()

def manifest():
    import torch,triton,matplotlib
    from cpu_backend import hardware
    preserve()
    files=[p for ext in ('*.py','*.cpp','*.cjs','*.html','*.js','*.md') for p in ROOT.glob(ext)]
    commands={
        'verify':['python -m unittest discover -v','python -m py_compile *.py','./cpu_build/cpu_selftest','python -m pip check','node test_dashboard.cjs'],
        'derive_only':['python final_evaluation.py','python bundle_dashboard.py','python final_evaluation.py --manifest'],
        'final_fairness_check':['python -u final_inference_check.py'],
        'historical_collection':['python real_benchmark.py --profile quick --output NEW/measurements.csv --warmup 30 --rep 70',
            'python inference_benchmark.py collect --output NEW','python inference_benchmark.py train --output NEW',
            'python inference_benchmark.py tune --output NEW','python inference_benchmark.py fusion --output NEW','python inference_benchmark.py mlp --output NEW',
            'python cpu_backend.py','python cpu_experiment.py --output NEW_CPU',
            'python robust_benchmark.py gemm --output NEW_GPU','python robust_benchmark.py inference --output NEW_GPU'],
        'collection_note':'NEW paths are placeholders. Repeated GPU runs intentionally use the existing frozen inference_results/forest.json. Never point historical overwrite-capable scripts at saved data.'}
    data=dict(verified_date_local='2026-11-30',generated_utc=datetime.now(timezone.utc).isoformat(),
        system=dict(platform=platform.platform(),python=sys.version,executable=sys.executable,
                    os_release=Path('/etc/os-release').read_text(),meminfo=Path('/proc/meminfo').read_text()),
        cpu=hardware(),gpu=dict(available=torch.cuda.is_available(),name=torch.cuda.get_device_name(),
            capability=torch.cuda.get_device_capability(),memory_bytes=torch.cuda.get_device_properties(0).total_memory,
            nvidia_smi=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True)),
        software=dict(torch=torch.__version__,cuda_build=torch.version.cuda,triton=triton.__version__,
            numpy=np.__version__,matplotlib=matplotlib.__version__,torch_config=torch.__config__.show(),
            pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)),
        cpu_build=read('cpu_build/build.json'),cpu_thread_environment=read('cpu_results_final/trial-0.json')['thread_env'],
        seeds=dict(inputs_and_forest=43,cpu_order='43 + trial',gpu_order='900 + trial',
            inference_order='1300 + trial',matched_graph_order='700 + trial; capture order 43 + trial',
            random_subsets='1000 * trial + seed; seed in [11,29,47]',bootstrap=43),
        protocols=dict(cpu='CPU_RESULTS.md',gpu='ROBUST_PROTOCOL.md',audit='AUDIT.md',matched_graph='final_inference_check.py'),commands=commands,
        historical_sha256=historical_hashes(),source_document_sha256={p.name:digest(p) for p in sorted(files)},
        final_derived_sha256={p.name:digest(p) for p in OUT.glob('*') if p.is_file() and p.name!='reproducibility.json'})
    (OUT/'reproducibility.json').write_text(json.dumps(data,indent=2))
    print('Wrote final_results/reproducibility.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',action='store_true');a=p.parse_args()
    manifest() if a.manifest else evaluate()
