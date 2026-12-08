"""Matched PyTorch/KernelLab CUDA Graph check; new evidence, old files untouched."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
import torch
from inference_benchmark import prepare_mlp,verify

ROOT=Path('final_results')

def run(trial):
    torch.manual_seed(43);cases=[]
    model=json.loads(Path('inference_results/forest.json').read_text())
    for batch in (32,128):
        net=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.ReLU(),torch.nn.Linear(256,64,bias=False)).cuda().half().eval()
        x=torch.randn(batch,128,device='cuda',dtype=torch.float16)
        eager=net(x)
        ref=((x.double()@net[0].weight.T.double()+net[0].bias.double()).relu().half().double()@net[2].weight.T.double()).half()
        start=perf_counter();forward,layers=prepare_mlp(net,x,model);torch.cuda.synchronize()
        preparation_ms=(perf_counter()-start)*1000
        functions={'pytorch':lambda:net(x),'kernellab':lambda:forward(x)}
        graphs={};outputs={};capture={}
        for name in random.Random(43+trial).sample(list(functions),2):
            for _ in range(10):functions[name]()
            torch.cuda.synchronize();start=perf_counter()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):outputs[name]=functions[name]()
            graph.replay();torch.cuda.synchronize()
            capture[name]=(perf_counter()-start)*1000;graphs[name]=graph
            verify(outputs[name],eager,ref)
        x.neg_();changed=net(x)
        for name,graph in graphs.items():
            graph.replay();torch.testing.assert_close(outputs[name],changed,atol=.002,rtol=.0011)
        x.neg_()
        for graph in graphs.values():
            for _ in range(10):graph.replay()
        torch.cuda.synchronize()
        wall={name:[] for name in graphs};device={name:[] for name in graphs}
        rng=random.Random(700+trial)
        for _ in range(101):
            for name in rng.sample(list(graphs),2):
                torch.cuda.synchronize();start=perf_counter();graphs[name].replay();torch.cuda.synchronize()
                wall[name].append((perf_counter()-start)*1e6)
        # Same event protocol for both: repeat graph launches, no nested capture.
        first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
        for _ in range(21):
            for name in rng.sample(list(graphs),2):
                first.record()
                for _ in range(32):graphs[name].replay()
                last.record();last.synchronize()
                device[name].append(first.elapsed_time(last)*1000/32)
        cases.append(dict(batch=batch,layers=layers,preparation_ms=preparation_ms,
            capture_ms=capture,wall_us=wall,event_us=device,correct=True,
            warm_median_us={k:median(v) for k,v in wall.items()}))
        print('Matched graphs',trial,batch,cases[-1]['warm_median_us'],flush=True)
    return dict(trial=trial,device=torch.cuda.get_device_name(),torch=torch.__version__,seed=43,cases=cases)

def main():
    p=argparse.ArgumentParser();p.add_argument('--trial',type=int);a=p.parse_args();ROOT.mkdir(exist_ok=True)
    if a.trial is not None:
        path=ROOT/f'matched_graphs-{a.trial}.json'
        if path.exists():raise FileExistsError(path)
        with torch.inference_mode():data=run(a.trial)
        path.write_text(json.dumps(data,indent=2));return
    for trial in range(3):
        if (ROOT/f'matched_graphs-{trial}.json').exists():continue
        with tempfile.TemporaryDirectory(prefix='kernellab-final-') as temp:
            subprocess.run([sys.executable,__file__,'--trial',str(trial)],
                env=dict(os.environ,TRITON_CACHE_DIR=temp+'/triton'),check=True)

if __name__=='__main__':main()
