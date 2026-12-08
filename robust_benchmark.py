"""Repeated held-out GPU and inference study; immutable per-trial outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter
from statistics import median
import traceback

import torch
from inference_benchmark import BY_ID, inputs, device_us, verify, ranking, prepare_mlp
from real_benchmark import CONFIGS, FULL_SHAPES

SHAPES = [(24,96,48),(48,48,48),(80,160,96),(192,192,192),
          (320,320,320),(640,640,640),(896,896,896),(1280,1280,1280),
          (64,1024,256),(1024,64,256),(256,1024,768),(768,256,1024),
          (128,1536,512),(1536,128,512),(1024,2048,768),(2048,1024,768)]
MODEL = Path(__file__).resolve().parent/'inference_results/forest.json'

def sync_time(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (perf_counter()-start)*1000

def gemm(trial):
    from real_benchmark import launch
    model = json.loads(MODEL.read_text())
    assert not set(SHAPES).intersection(map(tuple,model['training_shapes']))
    assert not set(SHAPES).intersection(FULL_SHAPES)
    assert model['device']==torch.cuda.get_device_name()
    rng=random.Random(900+trial)
    cases=[]
    for shape in rng.sample(SHAPES,len(SHAPES)):
        a,b=inputs(shape,'transposed')
        ref=(a.double()@b.double()).half()
        eager=a@b
        out=torch.empty_like(eager)
        compile_ms={}
        # Explicit shared precompilation makes all online methods warm-cache.
        for cfg in rng.sample(CONFIGS,len(CONFIGS)):
            _,ms=sync_time(lambda:launch(a,b,out,cfg))
            verify(out,eager,ref)
            compile_ms[cfg.id]=ms
        policies=['fixed','forest']+[f'random-{seed}' for seed in (11,29,47)]+['exhaustive']
        results=[]
        for policy in rng.sample(policies,len(policies)):
            start=perf_counter()
            if policy=='forest':
                ids=ranking(model,shape,'transposed')[0][:3]
            elif policy=='fixed':
                ids=['C04']
            elif policy.startswith('random'):
                ids=random.Random(trial*1000+int(policy.split('-')[1])).sample(list(BY_ID),3)
            else:
                ids=rng.sample(list(BY_ID),12)
            trials=[]
            for cid in ids:
                cfg=BY_ID[cid]
                out.fill_(float('nan'))
                launch(a,b,out,cfg)
                verify(out,eager,ref)
                trials.append(dict(id=cid,us=device_us(lambda:launch(a,b,out,cfg))))
            torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1000
            results.append(dict(policy=policy,selected=min(trials,key=lambda r:r['us'])['id'],
                                candidates=len(ids),tuning_ms=elapsed,trials=trials))
        scores={}
        for cfg in rng.sample(CONFIGS,12):
            scores[cfg.id]=device_us(lambda:launch(a,b,out,cfg))
        for r in results:
            r['score_us']=scores[r['selected']]
            r['regret_pct']=100*(r['score_us']/min(scores.values())-1)
            r['speedup']=scores['C04']/r['score_us']
        cases.append(dict(shape=shape,first_launch_ms=compile_ms,score_us=scores,policies=results))
        print('GEMM',trial,shape,flush=True)
    return cases

def inference(trial):
    from real_benchmark import launch
    torch.manual_seed(43)
    model=json.loads(MODEL.read_text())
    cases=[]
    for batch in (32,128):
        net=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.ReLU(),
                                torch.nn.Linear(256,64,bias=False)).cuda().half().eval()
        x=torch.randn(batch,128,device='cuda',dtype=torch.float16)
        ref=((x.double()@net[0].weight.T.double()+net[0].bias.double()).relu().half().double()
             @net[2].weight.T.double()).half()
        eager,cold_eager=sync_time(lambda:net(x))
        compiled=torch.compile(net,fullgraph=True,mode='default')
        compiled_out,cold_compiled=sync_time(lambda:compiled(x))
        (forward,layers),prep=sync_time(lambda:prepare_mlp(net,x,model))
        y,cold_kernel=sync_time(lambda:forward(x))
        h=torch.empty(batch,256,device=x.device,dtype=x.dtype)
        out=torch.empty(batch,64,device=x.device,dtype=x.dtype)
        def preallocated():
            launch(x,net[0].weight.T,h,BY_ID[layers[0]['selected']],net[0].bias)
            launch(h,net[2].weight.T,out,BY_ID[layers[1]['selected']])
            return out
        for _ in range(5): preallocated()
        torch.cuda.synchronize()
        start=perf_counter()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            preallocated()
        graph.replay()
        torch.cuda.synchronize()
        capture_ms=(perf_counter()-start)*1000
        def replay():
            graph.replay()
            return out
        functions={'eager':lambda:net(x),'compiled':lambda:compiled(x),
                   'kernellab':lambda:forward(x),'preallocated':preallocated,'graph':replay}
        cold={'eager':cold_eager,'compiled':cold_compiled,'kernellab':prep+cold_kernel,
              'preallocated':prep+cold_kernel,'graph':prep+cold_kernel+capture_ms}
        errors={}
        for name,fn in functions.items():
            actual=fn()
            verify(actual,eager,ref)
            errors[name]=(actual.float()-eager.float()).abs().max().item()
        profiles={}
        # CPU activity works even when WSL CUPTI device tracing is unavailable.
        for name,fn in functions.items():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                fn()
                torch.cuda.synchronize()
            profiles[name]=[dict(op=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total)
                            for e in prof.key_averages()]
        # Same changed input contents for replay and all other methods.
        x.neg_()
        changed=net(x)
        for fn in functions.values():
            torch.testing.assert_close(fn(),changed,atol=.002,rtol=.0011)
        x.neg_()
        for fn in functions.values():
            for _ in range(10): fn()
        torch.cuda.synchronize()
        wall={k:[] for k in functions}
        enqueue={k:[] for k in functions}
        rng=random.Random(1300+trial)
        for _ in range(51):
            for name in rng.sample(list(functions),len(functions)):
                torch.cuda.synchronize()
                start=perf_counter()
                functions[name]()
                enqueued=perf_counter()
                torch.cuda.synchronize()
                end=perf_counter()
                enqueue[name].append((enqueued-start)*1e6)
                wall[name].append((end-start)*1e6)
        device={}
        for name in rng.sample(list(functions),len(functions)):
            if name == 'graph':
                start_event=torch.cuda.Event(enable_timing=True)
                end_event=torch.cuda.Event(enable_timing=True)
                samples=[]
                for _ in range(21):
                    start_event.record()
                    graph.replay()
                    end_event.record()
                    end_event.synchronize()
                    samples.append(start_event.elapsed_time(end_event)*1000)
                device[name]=median(samples)
            else:
                device[name]=device_us(functions[name])
        empty=[sync_time(lambda:None)[1]*1000 for _ in range(51)]
        cases.append(dict(batch=batch,cold_ms=cold,preparation_ms=prep,capture_ms=capture_ms,
                          layers=layers,errors=errors,wall_us=wall,enqueue_us=enqueue,
                          device_us=device,empty_sync_us=empty,cpu_profile=profiles))
        print('MLP',trial,batch,{k:median(v) for k,v in wall.items()},flush=True)
    return cases

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['gemm','inference','worker'])
    p.add_argument('--output',type=Path,default=Path('robust_results'))
    p.add_argument('--kind',choices=['gemm','inference'])
    p.add_argument('--trial',type=int)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=='worker':
        path=a.output/f'{a.kind}-{a.trial}.json'
        if path.exists(): raise FileExistsError(path)
        start=perf_counter()
        with torch.inference_mode():
            data=gemm(a.trial) if a.kind=='gemm' else inference(a.trial)
        path.write_text(json.dumps(dict(trial=a.trial,device=torch.cuda.get_device_name(),
            torch=torch.__version__,model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            worker_body_ms=(perf_counter()-start)*1000,cases=data),indent=2),encoding='utf-8')
    else:
        for trial in range(3):
            if (a.output/f'{a.stage}-{trial}.json').exists():
                print('Existing immutable trial',a.stage,trial);continue
            with tempfile.TemporaryDirectory(prefix='kernellab-robust-') as temp:
                env=dict(os.environ,TRITON_CACHE_DIR=temp+'/triton',TORCHINDUCTOR_CACHE_DIR=temp+'/inductor')
                cmd=[sys.executable,__file__,'worker','--output',str(a.output),'--kind',a.stage,'--trial',str(trial)]
                start=perf_counter()
                subprocess.run(cmd,env=env,check=True)
                (a.output/f'{a.stage}-{trial}-process.json').write_text(json.dumps(
                    dict(launch_to_exit_ms=(perf_counter()-start)*1000)))
if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc()
        raise
