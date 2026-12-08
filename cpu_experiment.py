"""Measured FP32 CPU study. No changes to historical GPU/CPU artifacts."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter
import numpy as np
import torch
from cpu_backend import Backend, BUILD, hardware

TRAIN=[(128,128,128),(256,256,256),(512,512,512),(768,768,768),
       (128,512,256),(512,128,256),(256,768,384),(768,256,384)]
TEST=[(192,192,192),(384,384,384),(640,640,640),
      (96,640,320),(640,96,320),(384,768,512)]

def configs(backend):
    return [dict(id=f'B{tile}T{t}',tile=tile,threads=t,kind='blocked')
            for tile in (16,32,64,128) for t in (1,2,4,8) if t<=backend.max_threads]

def tensors(shape,seed=43):
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(seed)
    m,n,k=shape
    a=torch.randn(m,k,generator=g);b=torch.randn(k,n,generator=g)
    return a,b,torch.empty(m,n),a.double()@b.double()

def measure(backend,a,b,out,ref,cfg):
    t=cfg['threads'];torch.set_num_threads(t)
    if cfg['kind']=='torch':
        def run():torch.mm(a,b,out=out)
        def timed(repeats):
            start=perf_counter()
            for _ in range(repeats):run()
            return (perf_counter()-start)*1e6/repeats
    else:
        kw=dict(tile=cfg['tile'],threads=t,naive=cfg['kind']=='naive')
        def run():backend.run(a,b,out,**kw)
        def timed(repeats):return backend.time(a,b,out,**kw,repeats=repeats)
    out.fill_(float('nan'))
    run()
    torch.testing.assert_close(out.double(),ref,atol=5e-4,rtol=1e-4)
    error=(out.double()-ref).abs().max().item()
    # Native timing excludes ctypes/Python; PyTorch includes Python dispatch.
    run();run()
    pilot=timed(1)
    repeats=max(1,min(64,math.ceil(5000/pilot)))
    samples=[timed(repeats) for _ in range(7)]
    return dict(**cfg,latency_us=median(samples),q25_us=float(np.percentile(samples,25)),
                q75_us=float(np.percentile(samples,75)),samples_us=samples,
                repeats_per_sample=repeats,max_abs_error=error,correct=True)

def rank(shape,training,candidates):
    """Three nearest TRAIN shapes, average log latency per candidate. Never test rows."""
    if any(tuple(r['shape']) not in TRAIN for r in training):
        raise ValueError('Only the declared training shapes may rank CPU configurations')
    nearest=sorted(TRAIN,key=lambda s:np.linalg.norm(np.log2(s)-np.log2(shape)))[:3]
    scores={c['id']:np.mean([math.log(r['latency_us']) for r in training
                            if tuple(r['shape']) in nearest and r['id']==c['id']]) for c in candidates}
    if not all(np.isfinite(list(scores.values()))):raise ValueError('Incomplete training sweep')
    return sorted(candidates,key=lambda c:scores[c['id']])

def worker(trial,root):
    torch.set_num_interop_threads(1)
    backend=Backend();candidates=configs(backend);rng=random.Random(43+trial)
    baselines=[dict(id='naive',tile=1,threads=1,kind='naive')]+[
        dict(id=f'PT{t}',tile=0,threads=t,kind='torch') for t in (1,2,4,8) if t<=backend.max_threads]
    training=[];measurements=[];comparisons=[]
    start=perf_counter()
    # Complete training collection before any held-out evaluation.
    for split,shapes in [('train',TRAIN),('test',TEST)]:
        for shape in rng.sample(shapes,len(shapes)):
            a,b,out,ref=tensors(shape)
            selections=[]
            if split=='test':
                policies=['fixed','heuristic','random-11','random-29','random-47','exhaustive']
                for policy in rng.sample(policies,len(policies)):
                    begin=perf_counter()
                    if policy=='fixed':chosen=[next(c for c in candidates if c['id']=='B64T1')]
                    elif policy=='heuristic':chosen=rank(shape,training,candidates)[:3]
                    elif policy.startswith('random'):
                        chosen=random.Random(trial*1000+int(policy.split('-')[1])).sample(candidates,3)
                    else:chosen=rng.sample(candidates,len(candidates))
                    ranking_ms=(perf_counter()-begin)*1000
                    trials=[measure(backend,a,b,out,ref,c) for c in chosen]
                    selected=min(trials,key=lambda r:r['latency_us'])['id']
                    selections.append(dict(trial=trial,shape=shape,policy=policy,selected=selected,
                        candidates=len(chosen),ranking_ms=ranking_ms,
                        tuning_ms=(perf_counter()-begin)*1000,trials=trials))
            # Independent sweep scores frozen policy choices, including baselines.
            scores={}
            for cfg in rng.sample(candidates+baselines,len(candidates+baselines)):
                row=dict(trial=trial,shape=shape,split=split,**measure(backend,a,b,out,ref,cfg))
                row['gflops']=2*math.prod(shape)/row['latency_us']/1000
                measurements.append(row);scores[row['id']]=row['latency_us']
                if split=='train' and cfg['kind']=='blocked':training.append(row)
            oracle=min(scores[c['id']] for c in candidates)
            for r in selections:
                r.update(latency_us=scores[r['selected']],speedup=scores['B64T1']/scores[r['selected']],
                         regret_pct=100*(scores[r['selected']]/oracle-1),
                         pytorch_best_us=min(scores[c['id']] for c in baselines if c['kind']=='torch'))
                comparisons.append(r)
            print('CPU',trial,split,shape,flush=True)
    return dict(trial=trial,hardware=hardware(),build=json.loads((BUILD/'build.json').read_text()),
                thread_env={k:os.environ.get(k) for k in ('OMP_PROC_BIND','OMP_PLACES','OMP_WAIT_POLICY','MKL_DYNAMIC')},
                worker_ms=(perf_counter()-start)*1000,measurements=measurements,comparisons=comparisons)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('cpu_results_final'))
    p.add_argument('--worker',type=int);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    if a.worker is not None:
        path=a.output/f'trial-{a.worker}.json'
        if path.exists():raise FileExistsError(path)
        try:result=worker(a.worker,a.output)
        except Exception as exc:
            (a.output/f'failure-{a.worker}.txt').write_text(repr(exc));raise
        path.write_text(json.dumps(result,indent=2));return
    # Verify that every pre-existing measurement stays unchanged.
    paths=[Path(p) for p in ('measurements.csv','comparison.csv','comparison.png','cpu_measurements.csv')]
    paths += list(Path('inference_results').glob('*'))+list(Path('robust_results').glob('*'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    manifest=a.output/'preserved_inputs.json'
    if manifest.exists():assert json.loads(manifest.read_text())==hashes
    else:manifest.write_text(json.dumps(hashes,indent=2))
    for trial in range(3):
        if (a.output/f'trial-{trial}.json').exists():continue
        env=dict(os.environ,OMP_PROC_BIND='false',OMP_PLACES='cores',OMP_WAIT_POLICY='PASSIVE',MKL_DYNAMIC='FALSE')
        start=perf_counter()
        subprocess.run([sys.executable,__file__,'--output',str(a.output),'--worker',str(trial)],env=env,check=True)
        (a.output/f'process-{trial}.json').write_text(json.dumps(dict(wall_ms=(perf_counter()-start)*1000)))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())

if __name__=='__main__':main()
