"""Benchmark a CPU PyTorch matrix multiplication with varying thread counts.

Educational CPU *baseline*, NOT an independently written CPU kernel.
FP32 CPU results should not be directly compared with FP16 Triton GPU results.
"""
from __future__ import annotations
import argparse
import csv
import os
import platform
import time
from pathlib import Path
from statistics import median

import torch


def bench(a, b, reference, threads: int, repeats: int):
    torch.set_num_threads(threads)
    if torch.get_num_threads() != threads:
        raise RuntimeError(f'PyTorch did not apply the requested {threads} threads')
    out = torch.empty_like(a)
    for _ in range(2):
        torch.mm(a, b, out=out)
    timings = []
    for _ in range(repeats):
        begin = time.perf_counter()
        torch.mm(a, b, out=out)
        timings.append((time.perf_counter()-begin)*1e6)
    actual = out.double()
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=5e-4)
    return median(timings), (actual - reference).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('cpu_measurements.csv'))
    parser.add_argument('--sizes', default='256,512,1024')
    parser.add_argument('--threads', default='1,2,4,8')
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    sizes = [int(v) for v in args.sizes.split(',')]
    threads = sorted(set(min(int(v), os.cpu_count() or 1) for v in args.threads.split(',')))
    if any(v <= 0 for v in sizes+threads) or args.repeats <= 0:
        parser.error('sizes, threads and repeats must be positive.')
    rows = []
    hardware = platform.processor() or platform.machine()
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        hardware = next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                         if line.startswith('model name')), hardware)
    torch.manual_seed(43)
    print(f'CPU: {hardware}; PyTorch {torch.__version__}; threads={threads}')
    for m in sizes:
        torch.set_num_threads(1)
        a = torch.randn(m, m, dtype=torch.float32, device='cpu')
        b = torch.randn_like(a)
        reference = torch.mm(a.double(), b.double())
        for t in threads:
            us, error = bench(a, b, reference, t, args.repeats)
            print(f'  {m}x{m}, {t} thread(s): {us:.1f} us, max abs error={error:.3g}')
            rows.append(dict(M=m, N=m, K=m, precision='fp32', threads=t, latency_us=f'{us:.4f}',
                             device=f'CPU: {hardware}', repeats=args.repeats, max_abs_error=f'{error:.9g}'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote CPU baseline: {args.output}')

if __name__=='__main__':
    main()
