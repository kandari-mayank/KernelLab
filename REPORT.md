# KernelLab | Architecture-aware ML kernel optimization

This report describes the original four-shape GEMM study. A subsequent local experiment tested a Random Forest, live candidate selection and a two-layer MLP. Its timings and numerical checks are recorded separately. [Inference findings](INFERENCE.md)

**Research question.** On an RTX 5060 Laptop GPU, can prior measurements identify three promising FP16 matrix-multiplication kernels for a new matrix shape? In the saved four-shape experiment, the shortlist recovered the fastest measured configuration on three shapes and beat the fixed kernel on all four. Its geometric-mean execution speedup over fixed was **1.1968×**. [GPU sweep](measurements.csv) · [Held-out results](comparison.csv)

## Method

For (M × K) and (K × N) contiguous matrices, the Triton kernel computes an (M × N) product in tiles, accumulates in FP32 and stores FP16 outputs. The 12 configurations vary tile dimensions (M 16–128, N 32–256, K 32 or 64), warps (4 or 8) and pipeline stages (2 or 3). Fixed C04 uses a 64 × 64 × 32 tile, four warps and two stages. These are 12 specific combinations. The sweep cannot isolate each parameter’s individual effect. [Kernel and configuration definitions](real_benchmark.py)

Experiments ran locally in WSL2 Ubuntu 24.04.4 with PyTorch 2.11.0+cu128 and Triton 3.6.0. On the RTX 5060 Laptop GPU (8151 MiB), each configuration used the same seeded inputs as its competitors for that shape. Before timing, the benchmark filled the output with NaNs, launched the kernel and compared every element with GPU `torch.mm` at `atol=0.25`, `rtol=0.02`. All 48 saved measurements had zero maximum absolute difference. Triton’s event benchmark reports mean execution latency after compilation, with 30 ms warm-up and 70 ms repetition budgets. Both kernels use device-resident inputs and preallocated output. [Run log](quick_benchmark.log)

Each evaluation fold held out one entire shape. The selector used 36 measurements from the other three shapes on the same device and at the same precision. It ranked configurations by the weighted mean of log(kernel latency / PyTorch latency) on those shapes. A neighbor at Euclidean distance (d) in log₂(M, N, K) coordinates received weight 1/(0.25 + d). Only after freezing the shortlist did the evaluator consult the held-out rows to select the fastest of the three, score C04 and identify the fastest of all twelve. [Evaluator](analyze_results.py)

## GPU results

| Held-out M × N × K | Fixed C04 (µs) | Best of top 3 (µs) | Best of all 12 (µs) | PyTorch (µs) |
| --- | ---: | ---: | ---: | ---: |
| 256 × 256 × 256 | 14.02 | C09 · 11.05 | C09 · 11.05 | 11.41 |
| 512 × 512 × 512 | 23.76 | C09 · 20.56 | C05 · 17.88 | 20.41 |
| 512 × 2048 × 512 | 53.01 | C07 · 43.33 | C07 · 43.33 | 42.88 |
| 1024 × 1024 × 1024 | 84.41 | C09 · 73.81 | C09 · 73.81 | 76.96 |

At 512³ the shortlist omitted C05 and took **15.03% longer** than the exhaustive winner. Across equally weighted shapes, shortlisted latency was **1.0356×** the exhaustive best. PyTorch itself was faster than the shortlist on two shapes. [Latency figure](comparison.png)

Fixed, shortlisted and exhaustive strategies evaluated **1, 3 and 12 configurations per shape**, respectively. Fixed C04 requires no search. Across the four folds, replaying top-3 used 12 candidate evaluations against 48 for exhaustive, a **75% candidate-count reduction**. Collecting the original dataset still required all 48 measurements. Elapsed tuning time was unmeasured.

## Separate CPU FP32 reference

On the AMD Ryzen 7 250, WSL exposed eight logical CPUs. For each square shape, PyTorch reused the same FP32 inputs across 1, 2, 4 and 8 threads. Each row reports the median of seven timed calls after two warm-ups. All 12 outputs passed against a single-thread FP64 reference (`atol=5e-4`, `rtol=1e-4`). The largest absolute error was 6.97 × 10⁻⁵. Four threads gave the lowest median in each saved workload. At 1024³, latency fell from 29.80 ms at one thread to 13.18 ms at four, a **2.26× within-CPU speedup**. Different precisions, kernels and timing protocols preclude a controlled CPU/GPU speedup claim. [CPU measurements](cpu_measurements.csv)

## Limits and follow-up

The headline uses one GPU, one seeded quick sweep and four held-out shapes. Selecting and reporting the minimum from the same timed observations makes close rankings sensitive to noise. A separate rehearsal illustrates this: the 256³ exhaustive winner changed from C09 to C05, and the 1024³ CPU winner changed from four to eight threads. The full GPU profile passed 132 checks in rehearsal. On an additional odd shape (65 × 97 × 71), all 12 configurations met the benchmark tolerance, while 247 of 6305 outputs per configuration missed a stricter PyTorch FP16 check (`atol=rtol=0.001`). Maximum difference was 0.03125 versus PyTorch FP16 and 0.00001526 versus a CPU FP64 product rounded to FP16. [Verification record](PROGRESS.md)

The next experiment would freeze the selector, randomize configuration order across repeated sessions, and independently retime selected kernels on new shapes. Measuring elapsed time from the first compilation through final selection would test whether fewer candidate evaluations translate into faster tuning. Energy, end-to-end model performance and transfer to a second GPU remain open.
