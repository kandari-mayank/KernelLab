"""Offline FP16 inference experiments on one CUDA device. See INFERENCE.md."""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

from latency_forest import features, predict, train
from real_benchmark import CONFIGS, launch

# Entire held-out shapes, including both layer shapes of each test MLP.
TRAIN_SHAPES = [(16,128,64), (64,256,128), (64,64,256), (96,128,256),
                (256,256,256), (512,512,512)]
TEST_SHAPES = [(batch,n,k) for batch in (32,128) for n,k in ((256,128),(64,256))]
BY_ID = {c.id:c for c in CONFIGS}
SEED = 43


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def device_us(fn, launches=32, samples=7):
    """Median GPU event time per call in an unrolled CUDA graph with resident data."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000/launches)
    value = median(times)
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f'Invalid device timing {value}')
    return value


def inputs(shape, layout):
    m,n,k = shape
    torch.manual_seed(SEED)
    a = torch.randn((m,k), device='cuda', dtype=torch.float16)
    weight = torch.randn((n,k), device='cuda', dtype=a.dtype) / math.sqrt(k)
    b = weight.T if layout == 'transposed' else weight.T.contiguous()
    return a,b


def verify(out, eager, accurate):
    torch.testing.assert_close(out, accurate, atol=2e-3, rtol=1.1e-3)
    torch.testing.assert_close(out, eager, atol=.02, rtol=.02)
    return (out.float()-eager.float()).abs().max().item()


def candidate(a, b, out, cfg, eager, accurate):
    out.fill_(float('nan'))
    launch(a,b,out,cfg)
    error = verify(out,eager,accurate)
    return dict(config_id=cfg.id, latency_us=device_us(lambda: launch(a,b,out,cfg)), max_abs_error=error)


def collect(directory):
    path = directory/'training.csv'
    device = torch.cuda.get_device_name(0)
    tasks = [(shape,layout) for shape in TRAIN_SHAPES for layout in ('row','transposed')]
    rng = random.Random(SEED)
    rng.shuffle(tasks)
    with path.with_suffix('.tmp').open('w', newline='') as stream:
        writer = None
        for shape, layout in tasks:
            a,b = inputs(shape,layout)
            eager = a@b
            accurate = (a.double() @ b.double()).half()
            out = torch.empty_like(eager)
            for cfg in rng.sample(CONFIGS,len(CONFIGS)):
                try:
                    result = candidate(a,b,out,cfg,eager,accurate)
                except Exception as exc:
                    raise RuntimeError(f'training {shape} {layout} {cfg.id} failed') from exc
                record = dict(M=shape[0],N=shape[1],K=shape[2],dtype='fp16',layout=layout,
                              device=device, **asdict(cfg), **result)
                del record['id']
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
            stream.flush()
            print('measured',shape,layout,flush=True)
    path.with_suffix('.tmp').replace(path)


def load_model(directory, shape):
    model = json.loads((directory/'forest.json').read_text())
    if list(shape) in model['training_shapes']:
        raise ValueError(f'Test shape {shape} occurs in forest training data')
    if model['device'] != torch.cuda.get_device_name(0):
        raise ValueError('Forest training and inference devices differ')
    return model


def ranking(model, shape, layout):
    estimates = {c.id:predict(model['trees'],features(shape,'fp16',layout,asdict(c))) for c in CONFIGS}
    return sorted(estimates, key=lambda key: (estimates[key],key)), estimates


def tune_case(directory, index, strategy, path):
    shape = TEST_SHAPES[index]
    model = load_model(directory,shape)
    a,b = inputs(shape,'transposed')
    eager = a@b
    accurate = (a.double()@b.double()).half()
    out = torch.empty_like(eager)
    rng = random.Random(SEED + index)
    torch.cuda.synchronize()
    start = perf_counter()
    estimates = {}
    if strategy == 'forest':
        ranked, estimates = ranking(model,shape,'transposed')
        ids = ranked[:3]
    elif strategy == 'fixed':
        ids = ['C04']
    elif strategy == 'random':
        ids = rng.sample(list(BY_ID),3)
    else:
        # Independent score sweep uses a different order from exhaustive search.
        ids = random.Random(SEED+index+(100 if strategy=='score' else 0)).sample(list(BY_ID),len(CONFIGS))
    trials = []
    for cid in ids:
        try:
            trials.append(candidate(a,b,out,BY_ID[cid],eager,accurate))
        except Exception as exc:
            raise RuntimeError(f'{strategy} {shape} {cid} failed') from exc
    best = min(trials,key=lambda r:r['latency_us'])
    torch.cuda.synchronize()
    elapsed = (perf_counter()-start)*1000
    save(path,dict(strategy=strategy, selected=best['config_id'], candidates=len(trials),
                   tuning_wall_ms=elapsed, predicted_us=estimates, trials=trials))


def tune(directory):
    cases = []
    for index, shape in enumerate(TEST_SHAPES):
        load_model(directory,shape)
        strategies = ['fixed','random','forest','exhaustive']
        random.Random(SEED+index).shuffle(strategies)
        runs = []
        # Each strategy pays for its own Triton JIT. No measurements are shared
        # during selection. Driver/OS caches are outside this experiment.
        for strategy in strategies + ['score']:
            with tempfile.TemporaryDirectory(prefix='kernellab-strategy-') as temp:
                path = Path(temp)/'case.json'
                cmd = [sys.executable, __file__, 'worker','--output',str(directory),
                       '--case',str(index),'--strategy',strategy,'--worker-result',str(path)]
                env = dict(os.environ, TRITON_CACHE_DIR=str(Path(temp)/'triton'))
                started = perf_counter()
                subprocess.run(cmd, env=env, check=True)
                worker_ms = (perf_counter()-started)*1000
                result = json.loads(path.read_text())
                result['worker_wall_ms'] = worker_ms
            if strategy == 'score':
                scores = {r['config_id']:r['latency_us'] for r in result['trials']}
            else:
                runs.append(result)
            print(shape,strategy,result['selected'],f"{result['tuning_wall_ms']:.1f} ms",flush=True)
        oracle = min(scores,key=scores.get)
        for r in runs:
            us = scores[r['selected']]
            r.update(score_us=us, regret_pct=100*(us/scores[oracle]-1), speedup_vs_fixed=scores['C04']/us)
        cases.append(dict(shape=shape,layout='transposed',dtype='fp16',oracle=oracle,
                          score_latencies_us=scores,strategies=runs))
    save(directory/'tuning.json',dict(device=torch.cuda.get_device_name(0),seed=SEED,cases=cases))


def check_fusion(directory):
    cases = []
    for shape in [(65,97,71), TEST_SHAPES[0], TEST_SHAPES[2]]:
        a,b = inputs(shape,'transposed')
        bias = torch.linspace(-0.5,0.5,shape[1],device=a.device,dtype=a.dtype)
        def pytorch():
            return torch.nn.functional.linear(a,b.T,bias).relu()
        eager = pytorch()
        accurate = (a.double()@b.double()+bias.double()).relu().half()
        out = torch.empty_like(eager)
        checks = []
        for cfg in CONFIGS:
            try:
                out.fill_(float('nan'))
                launch(a,b,out,cfg,bias)
                error = verify(out,eager,accurate)
                checks.append(dict(config_id=cfg.id, max_abs_error=error,
                                   max_abs_error_fp64=(out.float()-accurate.float()).abs().max().item()))
            except Exception as exc:
                raise RuntimeError(f'fused {shape} {cfg.id} failed') from exc
        fixed = BY_ID['C04']
        def unfused():
            launch(a,b,out,fixed)
            return (out+bias).relu()
        # The unfused path rounds GEMM to FP16 before adding the bias.
        verify(unfused(),eager,accurate)
        times = dict(torch_us=device_us(pytorch), unfused_us=device_us(unfused),
                     fused_us=device_us(lambda: launch(a,b,out,fixed,bias)))
        cases.append(dict(shape=shape, dtype='fp16', layout='transposed', config_id='C04',
                          checks=checks, **times))
        print('fused',shape,len(checks),'passed',times,flush=True)
    save(directory/'fusion.json',dict(device=torch.cuda.get_device_name(0),cases=cases))


def tune_layer(a, layer, model, relu):
    b = layer.weight.T
    shape = (a.shape[0],b.shape[1],a.shape[1])
    ids, estimates = ranking(model,shape,'transposed')
    accurate = a.double() @ b.double()
    eager = layer(a)
    bias = None
    if relu:
        bias = layer.bias
        accurate = (accurate+bias.double()).relu()
        eager = eager.relu()
    accurate = accurate.half()
    out = torch.empty_like(eager)
    trials = []
    for cid in ids[:3]:
        cfg = BY_ID[cid]
        out.fill_(float('nan'))
        try:
            launch(a,b,out,cfg,bias)
            error = verify(out,eager,accurate)
            us = device_us(lambda: launch(a,b,out,cfg,bias))
        except Exception as exc:
            raise RuntimeError(f'MLP {shape} {cid} failed') from exc
        trials.append(dict(config_id=cid, predicted_gemm_us=estimates[cid], kernel_us=us,
                           max_abs_error=error))
    chosen = min(trials,key=lambda r:r['kernel_us'])['config_id']
    launch(a,b,out,BY_ID[chosen],bias)
    return chosen, out, dict(shape=shape, fused_relu=relu, selected=chosen, trials=trials)


def wall_times(functions, repeats=41):
    rng = random.Random(SEED)
    times = {name:[] for name in functions}
    for fn in functions.values():
        for _ in range(8):
            fn()
    torch.cuda.synchronize()
    for _ in range(repeats):
        for name in rng.sample(list(functions),len(functions)):
            torch.cuda.synchronize()
            start = perf_counter()
            functions[name]()
            torch.cuda.synchronize()
            times[name].append((perf_counter()-start)*1e6)
    return times


def prepare_mlp(network, example, model):
    """Tune once, then call forward on resident inputs of the same shape in inference_mode."""
    if (not isinstance(network,torch.nn.Sequential) or len(network) != 3
            or not isinstance(network[0],torch.nn.Linear) or network[0].bias is None
            or not isinstance(network[1],torch.nn.ReLU)
            or not isinstance(network[2],torch.nn.Linear) or network[2].bias is not None):
        raise ValueError('Expected Linear with bias, ReLU, then Linear without bias')
    if not example.is_cuda or model['device'] != torch.cuda.get_device_name(example.device):
        raise ValueError('Expected a resident input on the GPU used to train the forest')
    first, _, second = network
    shape = example.shape
    w1,w2 = first.weight.T,second.weight.T
    c1, hidden, row1 = tune_layer(example,first,model,True)
    c2, _, row2 = tune_layer(hidden,second,model,False)
    cfg1,cfg2 = BY_ID[c1],BY_ID[c2]

    def forward(x):
        if x.shape != shape:
            raise ValueError(f'Prepared for shape {shape}, received {x.shape}')
        h = x.new_empty((shape[0],first.out_features))
        y = x.new_empty((shape[0],second.out_features))
        launch(x,w1,h,cfg1,first.bias)
        launch(h,w2,y,cfg2)
        return y

    return forward, [row1,row2]


def mlp_case(directory, batch):
    torch.manual_seed(SEED)
    network = torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.ReLU(),
                                  torch.nn.Linear(256,64,bias=False)).to(device='cuda',dtype=torch.float16).eval()
    x = torch.randn((batch,128),device='cuda',dtype=torch.float16)
    first, _, second = network
    w1,w2 = first.weight.T,second.weight.T
    torch.cuda.synchronize()
    start = perf_counter()
    model = load_model(directory,(batch,256,128))
    if [batch,64,256] in model['training_shapes']:
        raise ValueError('Output layer shape occurs in training')
    optimized, layers = prepare_mlp(network,x,model)
    torch.cuda.synchronize()
    optimize_ms = (perf_counter()-start)*1000

    eager = network(x)
    hidden64 = (x.double()@w1.double()+first.bias.double()).relu().half()
    accurate = (hidden64.double()@w2.double()).half()
    actual = optimized(x)
    error = verify(actual,eager,accurate)
    # Check that reusing the plan consumes new input values.
    probe = -x
    torch.testing.assert_close(optimized(probe),network(probe),atol=2e-3,rtol=1.1e-3)
    functions = {'pytorch':lambda:network(x), 'kernellab':lambda:optimized(x)}
    device = {name:device_us(fn) for name,fn in functions.items()}
    times = wall_times(functions)
    return dict(batch=batch,seed=SEED,dimensions=[128,256,64],dtype='fp16',layout='transposed',
                layers=layers,optimization_wall_ms=optimize_ms,offline_forest_fit_ms=model['fit_ms'],
                max_abs_error=error,max_abs_error_fp64=(actual.float()-accurate.float()).abs().max().item(),
                device_us=device, end_to_end_us={k:median(v) for k,v in times.items()},
                wall_samples_us=times)


def run_mlp(directory):
    cases = []
    for index,batch in enumerate((32,128)):
        with tempfile.TemporaryDirectory(prefix='kernellab-mlp-') as temp:
            path = Path(temp)/'mlp.json'
            cmd = [sys.executable,__file__,'mlp-worker','--output',str(directory),
                   '--case',str(index),'--worker-result',str(path)]
            subprocess.run(cmd,env=dict(os.environ,TRITON_CACHE_DIR=str(Path(temp)/'triton')),check=True)
            case = json.loads(path.read_text())
        print('MLP',batch,'max error',case['max_abs_error'],'wall us',case['end_to_end_us'],
              'device us',case['device_us'],'optimization ms',case['optimization_wall_ms'],flush=True)
        cases.append(case)
    save(directory/'mlp.json',dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,
                                  triton=triton.__version__,cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['collect','train','tune','worker','fusion','mlp','mlp-worker'])
    parser.add_argument('--case', type=int, choices=range(len(TEST_SHAPES)))
    parser.add_argument('--strategy', choices=['fixed','random','forest','exhaustive','score'])
    parser.add_argument('--worker-result', type=Path)
    parser.add_argument('--output', type=Path, default=Path('inference_results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        run_stage(args, parser)
    except Exception:
        with (args.output/'failures.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(stage=args.stage,case=args.case,strategy=args.strategy,
                                         traceback=traceback.format_exc()))+'\n')
        raise


def run_stage(args, parser):
    with torch.inference_mode():
        if args.stage == 'collect':
            collect(args.output)
        elif args.stage == 'train':
            train(args.output)
        elif args.stage == 'tune':
            tune(args.output)
        elif args.stage == 'fusion':
            check_fusion(args.output)
        elif args.stage == 'mlp':
            run_mlp(args.output)
        elif args.stage == 'mlp-worker':
            if args.case not in (0,1) or not args.worker_result:
                parser.error('mlp-worker requires case 0 or 1 and worker-result')
            save(args.worker_result,mlp_case(args.output,(32,128)[args.case]))
        else:
            if args.case is None or not args.strategy or not args.worker_result:
                parser.error('worker requires case, strategy and worker-result')
            tune_case(args.output,args.case,args.strategy,args.worker_result)


if __name__ == '__main__':
    main()
