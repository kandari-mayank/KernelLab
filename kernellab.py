"""Unified local GEMM interface; architecture-specific precisions/configurations."""
import argparse
import json
from pathlib import Path
import random
from time import perf_counter
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--detect',action='store_true')
    p.add_argument('--target',choices=['cpu','nvidia'],default='cpu')
    p.add_argument('--shape',type=int,nargs=3,default=[256,256,256],metavar=('M','N','K'))
    p.add_argument('--strategy',choices=['fixed','exhaustive','random','predict'],default='fixed')
    p.add_argument('--tile',type=int,default=64);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--gpu-config',default='C04');p.add_argument('--seed',type=int,default=43)
    p.add_argument('--cpu-data',type=Path,default=Path('cpu_results_final/trial-0.json'))
    args=p.parse_args()
    from cpu_backend import hardware, Backend
    if args.detect:
        print(json.dumps(dict(cpu=hardware(),cuda_available=torch.cuda.is_available(),
              gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None),indent=2));return
    if min(args.shape)<=0:p.error('Positive dimensions required')
    begin=perf_counter()
    if args.target=='cpu':
        from cpu_experiment import configs,tensors,rank,measure
        backend=Backend();candidates=configs(backend)
        a,b,out,ref=tensors(args.shape,args.seed)
        setup_ms=(perf_counter()-begin)*1000;start=perf_counter()
        if args.strategy=='fixed':
            chosen=[dict(id=f'B{args.tile}T{args.threads}',kind='blocked',tile=args.tile,threads=args.threads)]
        elif args.strategy=='random':chosen=random.Random(args.seed).sample(candidates,3)
        elif args.strategy=='predict':
            training=[r for r in json.loads(args.cpu_data.read_text())['measurements'] if r['split']=='train' and r['kind']=='blocked']
            chosen=rank(args.shape,training,candidates)[:3]
        else:chosen=candidates
        trials=[measure(backend,a,b,out,ref,c) for c in chosen]
        tuning_ms=(perf_counter()-start)*1000
        winner=min(trials,key=lambda r:r['latency_us'])
        score=measure(backend,a,b,out,ref,{k:winner[k] for k in ('id','kind','tile','threads')})
        precision='fp32';device=hardware()['model'];prediction='nearest-training-shape heuristic'
    else:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        from inference_benchmark import inputs,verify,device_us,ranking,BY_ID
        from real_benchmark import launch
        a,b=inputs(tuple(args.shape),'row');out=torch.empty(args.shape[:2],device='cuda',dtype=torch.float16)
        ref=(a.double()@b.double()).half();eager=a@b
        torch.cuda.synchronize();setup_ms=(perf_counter()-begin)*1000;start=perf_counter()
        if args.strategy=='fixed':ids=[args.gpu_config]
        elif args.strategy=='random':ids=random.Random(args.seed).sample(list(BY_ID),3)
        elif args.strategy=='predict':ids=ranking(json.loads(Path('inference_results/forest.json').read_text()),tuple(args.shape),'row')[0][:3]
        else:ids=list(BY_ID)
        trials=[]
        for cid in ids:
            cfg=BY_ID[cid];launch(a,b,out,cfg);verify(out,eager,ref)
            trials.append(dict(id=cid,latency_us=device_us(lambda:launch(a,b,out,cfg))))
        torch.cuda.synchronize();tuning_ms=(perf_counter()-start)*1000
        winner=min(trials,key=lambda r:r['latency_us']);cfg=BY_ID[winner['id']]
        score=dict(latency_us=device_us(lambda:launch(a,b,out,cfg)))
        winner.update(vars(cfg));precision='fp16';device=torch.cuda.get_device_name();prediction='frozen Random Forest'
    print(json.dumps(dict(target=args.target,device=device,shape=args.shape,precision=precision,
        strategy=args.strategy,predictor=prediction if args.strategy=='predict' else None,
        selected=winner,candidates=len(trials),setup_ms=setup_ms,tuning_ms=tuning_ms,
        independent_latency_us=score['latency_us'],correct=True,transfers_included=False,
        timing_note='CPU native execution; GPU warm graph sequence. No cross-precision speed ratio.'),indent=2))

if __name__=='__main__':
    with torch.inference_mode(): main()
