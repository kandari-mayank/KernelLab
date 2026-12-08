"""Compact, live MLP demonstration using the existing KernelLab inference path.

Run in the verified WSL environment: python faculty_demo_terminal.py --batch 32
This command does not overwrite saved benchmark results.
"""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def _topology(lscpu):
    values = {}
    for line in lscpu.splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            values[key.strip()] = value.strip()
    try:
        cores = int(values['Core(s) per socket']) * int(values['Socket(s)'])
        threads = int(values['Thread(s) per core'])
    except (KeyError, ValueError):
        return None
    return cores, threads


def render_case(case, gpu, cpu_info, configs, source='LIVE GPU RUN'):
    batch = case['batch']
    dims = case['dimensions']
    pytorch_us = case['end_to_end_us']['pytorch']
    kernellab_us = case['end_to_end_us']['kernellab']
    delta_us = kernellab_us - pytorch_us
    delta_pct = 100 * abs(delta_us) / pytorch_us

    print('\n' + '=' * 64)
    print('KERNELLAB  |  GPU INFERENCE DEMONSTRATION')
    print('=' * 64)
    print(f'Source:       {source}; one process, not the repeated study')
    print(f'GPU:          {gpu}')
    print(f'CPU:          {cpu_info["model"]}')
    topology = _topology(cpu_info['lscpu'])
    if topology:
        cores, threads = topology
        print(f'CPU topology: {cores} cores x {threads} threads/core = '
              f'{cpu_info["logical_cpus"]} logical CPUs visible to WSL')
    else:
        print(f'Logical CPUs: {cpu_info["logical_cpus"]} visible to WSL')

    print('\nWORKLOAD')
    print(f'  Network:    {dims[0]} -> {dims[1]} -> {dims[2]} (FP16)')
    print(f'  Batch:      {batch} inputs; output shape {batch} x {dims[2]}')
    print('  Weights:    seeded test weights, not a trained classifier')

    print('\nKERNEL SELECTION  |  predicted top 3, timed on the GPU')
    for index, layer in enumerate(case['layers'], start=1):
        config_id = layer['selected']
        cfg = configs[config_id]
        operation = 'linear + bias + ReLU' if layer['fused_relu'] else 'linear'
        print(f'  Layer {index}:    {config_id}  |  tile {cfg.bm} x {cfg.bn} x {cfg.bk}'
              f'  |  {cfg.warps} warps  |  {cfg.stages} stages')
        print(f'              {operation}; {len(layer["trials"])} candidates tested')

    print('\nCORRECTNESS')
    print('  PyTorch and rounded FP64 checks: passed')
    print('  Changed-input check:             passed')
    print(f'  Maximum error versus PyTorch:    {case["max_abs_error"]:.6g}')
    print(f'  Maximum error versus FP64 ref:   {case["max_abs_error_fp64"]:.6g}')

    print('\nWARM FORWARD LATENCY  |  synchronized, no CUDA Graph')
    print(f'  PyTorch eager: {pytorch_us:9.2f} microseconds')
    print(f'  KernelLab:    {kernellab_us:9.2f} microseconds')
    if delta_us >= 0:
        print(f'  This run:    KernelLab {delta_us:.2f} microseconds '
              f'({delta_pct:.1f}%) slower')
    else:
        print(f'  This run:    KernelLab {-delta_us:.2f} microseconds '
              f'({delta_pct:.1f}%) faster')

    print('\nPREPARATION')
    print(f'  Load model + select/verify kernels: '
          f'{case["optimization_wall_ms"]:.1f} milliseconds')
    print('  May include first-use compilation; forest training is excluded.')
    print('\nLive timings can vary. Use the repeated study for research claims.')
    print('=' * 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=(32, 128), default=32)
    args = parser.parse_args()

    import torch
    from cpu_backend import hardware
    from inference_benchmark import mlp_case
    from real_benchmark import CONFIGS

    if not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this environment; run from WSL with GPU access')
    print('Running the live MLP correctness and timing check...', flush=True)
    with torch.inference_mode():
        case = mlp_case(ROOT / 'inference_results', args.batch)
    render_case(case, torch.cuda.get_device_name(0), hardware(),
                {cfg.id: cfg for cfg in CONFIGS})


if __name__ == '__main__':
    main()
