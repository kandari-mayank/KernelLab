"""Benchmark architecture-aware FP16 Triton GEMM configurations on an NVIDIA GPU.

This is a small experimental starter, not a validated research benchmark.
Outputs one CSV row per successfully measured kernel configuration.

Usage (Linux or WSL2 with working CUDA, PyTorch, and Triton):
    python real_benchmark.py --profile quick --output measurements.csv
    python real_benchmark.py --profile full --output measurements.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    import triton
    import triton.language as tl
    import triton.testing
except ImportError as exc:
    raise SystemExit(
        f"Missing package: {exc}. Install a CUDA-enabled PyTorch build and Triton "
        "in Linux/WSL2, following their official installation instructions."
    ) from exc


@dataclass(frozen=True)
class Config:
    id: str
    bm: int
    bn: int
    bk: int
    warps: int
    stages: int


CONFIGS = [
    Config('C01', 16, 32, 32, 4, 2),
    Config('C02', 32, 32, 32, 4, 2),
    Config('C03', 32, 64, 32, 4, 2),
    Config('C04', 64, 64, 32, 4, 2),
    Config('C05', 64, 64, 64, 4, 3),
    Config('C06', 64, 128, 32, 4, 2),
    Config('C07', 64, 128, 64, 4, 3),
    Config('C08', 128, 64, 32, 4, 2),
    Config('C09', 128, 64, 64, 4, 3),
    Config('C10', 128, 128, 32, 4, 2),
    Config('C11', 128, 128, 64, 8, 3),
    Config('C12', 128, 256, 64, 8, 3),
]

# Multiple workloads are important: the browser's predictor evaluates on a
# held-out workload using data from all the *other* workload shapes.
QUICK_SHAPES = [
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (512, 2048, 512),
]
FULL_SHAPES = QUICK_SHAPES + [
    (128, 512, 256),
    (384, 768, 384),
    (768, 1024, 512),
    (1024, 512, 2048),
    (2048, 512, 1024),
    (1536, 1536, 1536),
    (2048, 2048, 2048),
]


@triton.jit
def matmul_kernel(
    A, B, C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SBK: tl.constexpr, SBN: tl.constexpr, Bias, FUSED: tl.constexpr,
):
    """Block-tiled GEMM. A:[M,K], B:[K,N], C:[M,N] (contiguous FP16)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_idx = pid_m * BM + tl.arange(0, BM)
    n_idx = pid_n * BN + tl.arange(0, BN)
    k_idx = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k_block in range(tl.cdiv(K, BK)):
        offs_k = k_block * BK + k_idx
        a = tl.load(
            A + m_idx[:, None] * K + offs_k[None, :],
            mask=(m_idx[:, None] < M) & (offs_k[None, :] < K),
            other=0,
        )
        b = tl.load(
            B + offs_k[:, None] * SBK + n_idx[None, :] * SBN,
            mask=(offs_k[:, None] < K) & (n_idx[None, :] < N),
            other=0,
        )
        acc = tl.dot(a, b, acc)

    if FUSED:
        bias = tl.load(Bias + n_idx, mask=n_idx < N, other=0).to(tl.float32)
        acc = tl.maximum(acc + bias[None, :], 0.)
    tl.store(
        C + m_idx[:, None] * N + n_idx[None, :],
        acc.to(tl.float16),
        mask=(m_idx[:, None] < M) & (n_idx[None, :] < N),
    )


def launch(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, c: Config,
           bias_relu: torch.Tensor | None = None) -> None:
    m, k = a.shape
    kb, n = b.shape
    if kb != k or out.shape != (m, n) or not a.is_contiguous() or not out.is_contiguous():
        raise ValueError('Expected A[M,K] and C[M,N] contiguous, and B[K,N]')
    if not a.is_cuda or any(t.device != a.device or t.dtype != torch.float16 for t in (a,b,out)):
        raise ValueError('Expected FP16 tensors on the same CUDA device')
    if bias_relu is not None and (bias_relu.shape != (n,) or not bias_relu.is_contiguous()
                                  or bias_relu.device != a.device or bias_relu.dtype != a.dtype):
        raise ValueError('Expected a contiguous FP16 bias vector of length N on the input device')
    grid = (triton.cdiv(m, c.bm), triton.cdiv(n, c.bn))
    matmul_kernel[grid](
        a, b, out, m, n, k,
        BM=c.bm, BN=c.bn, BK=c.bk, SBK=b.stride(0), SBN=b.stride(1),
        Bias=out if bias_relu is None else bias_relu, FUSED=bias_relu is not None,
        num_warps=c.warps, num_stages=c.stages,
    )


def run(profile: str, output: Path, warmup: int, rep: int) -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            'No CUDA-enabled GPU detected. Run this in a compatible Linux/WSL2 '
            'environment with NVIDIA drivers and CUDA-enabled PyTorch.'
        )
    torch.manual_seed(43)
    device = torch.device('cuda:0')
    gpu_name = torch.cuda.get_device_name(device)
    shapes = QUICK_SHAPES if profile == 'quick' else FULL_SHAPES
    print(f'GPU: {gpu_name}')
    print(f'Profile: {profile}, {len(shapes)} workloads × {len(CONFIGS)} configurations')
    print('Timings exclude compilation, input allocation, and host-device transfers.')
    print('Benchmark timings are subject to clock, power, temperature, and system load.')

    fields = [
        'M', 'N', 'K', 'precision', 'config_id', 'bm', 'bn', 'bk',
        'warps', 'stages', 'latency_us', 'torch_latency_us',
        'max_abs_error', 'device', 'max_abs_error_fp64',
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    successes = 0
    with output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for idx, (m, n, k) in enumerate(shapes, 1):
            print(f'\n[{idx}/{len(shapes)}] A {m}×{k}, B {k}×{n}')
            a = torch.randn((m, k), device=device, dtype=torch.float16)
            b = torch.randn((k, n), device=device, dtype=torch.float16)
            out = torch.empty((m, n), device=device, dtype=torch.float16)
            torch_out = torch.empty_like(out)
            torch.mm(a, b, out=torch_out)
            rounded_reference = (a.double() @ b.double()).half()
            torch.cuda.synchronize()
            torch_ms = triton.testing.do_bench(
                lambda: torch.mm(a, b, out=torch_out),
                warmup=warmup, rep=rep,
            )
            print(f'  PyTorch torch.mm latency: {torch_ms * 1000:.2f} µs')

            for cfg in CONFIGS:
                try:
                    # An unwritten element must fail even if the previous kernel was correct.
                    out.fill_(float('nan'))
                    # First launch compiles the kernel; timing occurs *after* it.
                    launch(a, b, out, cfg)
                    torch.cuda.synchronize()
                    # FP16 output from FP32 accumulation permits small rounding differences.
                    torch.testing.assert_close(out, torch_out, rtol=2e-2, atol=2.5e-1)
                    torch.testing.assert_close(out, rounded_reference, rtol=1.1e-3, atol=2e-3)
                    ref_err = (out.float() - rounded_reference.float()).abs().max().item()
                    max_err = (out.float() - torch_out.float()).abs().max().item()
                    ms = triton.testing.do_bench(
                        lambda: launch(a, b, out, cfg),
                        warmup=warmup, rep=rep,
                    )
                    writer.writerow({
                        'M': m, 'N': n, 'K': k, 'precision': 'fp16',
                        'config_id': cfg.id, 'bm': cfg.bm, 'bn': cfg.bn,
                        'bk': cfg.bk, 'warps': cfg.warps, 'stages': cfg.stages,
                        'latency_us': f'{1000 * ms:.6f}',
                        'torch_latency_us': f'{1000 * torch_ms:.6f}',
                        'max_abs_error': f'{max_err:.8f}', 'device': gpu_name,
                        'max_abs_error_fp64': f'{ref_err:.8f}',
                    })
                    file.flush()
                    successes += 1
                    print(f'  {cfg.id}: {ms * 1000:.2f} µs, max error={max_err:.4g}')
                except Exception as exc:
                    # Unsupported configurations should not abort the entire study.
                    print(f'  {cfg.id}: SKIPPED ({type(exc).__name__}: {exc})', file=sys.stderr)

    print(f'\nSaved {successes} valid measurements to {output.resolve()}')
    if successes == 0:
        raise SystemExit('No valid configurations were measured. See errors above.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['quick', 'full'], default='quick')
    parser.add_argument('--output', type=Path, default=Path('measurements.csv'))
    parser.add_argument('--warmup', type=int, default=30, help='Triton bench warmup (ms)')
    parser.add_argument('--rep', type=int, default=70, help='Triton bench repetitions duration (ms)')
    args = parser.parse_args()
    if args.warmup <= 0 or args.rep <= 0:
        parser.error('Timing budgets must be positive')
    run(args.profile, args.output, args.warmup, args.rep)
