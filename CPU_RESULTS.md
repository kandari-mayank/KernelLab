# CPU FP32 backend: measured results

Hardware: **AMD Ryzen 7 250 w/ Radeon 780M Graphics**. WSL exposes 8 logical CPUs. Runtime ISA mask is 7 (AVX2, FMA, AVX512F); the build uses AVX2/FMA, not AVX-512 intrinsics.

## Implementation and protocol

Standalone C++ naive i-j-k reference and cache-blocked i-k-j kernel, OpenMP over independent output tiles, and compiler SIMD over contiguous columns. Tiles 16/32/64/128; threads 1/2/4/8. Output zeroing is inside kernel timing. No packing or hand-written register microkernel. GCC vectorization report confirms 32-byte vectors. Build flags: `-O3 -std=c++17 -march=x86-64-v3 -fopenmp -ffp-contract=fast`; no fast-math. Compile commands, compiler version, source hash, PyTorch build and hardware are saved in each raw trial. Build time is separate from tuning.

Three process trials cover eight training and six entirely disjoint test shapes. Seeded contiguous FP32 inputs are shared with PyTorch. Every configuration passes PyTorch FP64-reference checks with atol=5e-4 and rtol=1e-4 before timing. NaN-filled outputs detect incomplete writes. Two extra warm-ups precede a pilot; seven batches target at least 5 ms each (maximum 64 calls). Native steady-clock timing excludes Python/ctypes dispatch; PyTorch timing includes Python dispatch and uses preallocated output. Those paths are not perfectly overhead-equivalent. Allocation, input generation and FP64 reference calculation are outside kernel times.

Thread settings: OMP_PROC_BIND=false, OMP_PLACES=cores (binding disabled), OMP_WAIT_POLICY=PASSIVE, MKL_DYNAMIC=FALSE; PyTorch intra-op threads match each requested count, inter-op threads=1. Dynamic OpenMP teams are disabled. CPU scheduling, boost, thermals and Windows activity remain uncontrolled. A brief unified-interface CPU/GPU smoke run overlapped the first final trial; this is a potential disturbance, not a controlled idle-machine experiment.

Eight training shapes are too few to support a meaningful RF claim here. The reproducible prediction baseline averages log latencies over the three nearest training shapes in log2(M,N,K). Configuration identities encode tile and thread settings. Test timing never ranks candidates. The six-shape test set is not used to choose hyperparameters. CPU RF training is deferred; the existing GPU forest remains unchanged.

Each policy performs its own correctness, warm-up and measurement. Fixed evaluates B64T1; heuristic and each of three seeded random policies evaluate 3; exhaustive evaluates 16. Subsequent full sweeps independently score frozen choices. Ranking and complete selection wall times are separately recorded. Selection time includes validation and profiling overhead. Model collection, compilation and tensor setup are excluded and are not recovered by merely reducing online candidates.

## Held-out tuning

| Policy | Candidates | Geometric speedup vs B64T1 | 95% shape-bootstrap interval | Median tuning ms | Median regret % |
| --- | ---: | ---: | --- | ---: | ---: |
| fixed | 1 | 1.000 | 1.000–1.000 | 64.13 | 187.11 |
| heuristic | 3 | 2.101 | 1.680–2.640 | 176.19 | 19.83 |
| random | 3 | 2.138 | 1.581–2.733 | 188.91 | 20.85 |
| exhaustive | 16 | 2.180 | 1.594–2.856 | 1094.32 | 22.34 |

Bootstrap resamples entire test shapes (10,000 samples), after averaging log ratios within shape across trials/seeds. Only six shapes and three trials limit certainty. Independent retiming can give exhaustive positive regret. Candidate reduction (3 vs 16 = 81.25%) is distinct from elapsed time. No inference of RF superiority is possible because CPU RF was not trained.

## Kernel performance

| M x N x K | Best custom | Custom us | Best PyTorch threads | PyTorch us | PyTorch/custom ratio |
| --- | --- | ---: | --- | ---: | ---: |
| 128x128x128 | B128T1 | 164.76 | PT1 | 48.36 | 0.294 |
| 256x256x256 | B32T4 | 743.40 | PT1 | 366.73 | 0.493 |
| 512x512x512 | B128T4 | 3401.60 | PT8 | 1751.57 | 0.515 |
| 768x768x768 | B64T8 | 10273.80 | PT8 | 4401.26 | 0.428 |
| 128x512x256 | B64T8 | 813.76 | PT1 | 376.64 | 0.463 |
| 512x128x256 | B128T4 | 805.41 | PT2 | 390.64 | 0.485 |
| 256x768x384 | B64T8 | 2696.56 | PT2 | 1198.14 | 0.444 |
| 768x256x384 | B32T8 | 2682.11 | PT2 | 1063.27 | 0.396 |
| 192x192x192 | B64T4 | 389.28 | PT1 | 157.11 | 0.404 |
| 384x384x384 | B64T8 | 1709.29 | PT2 | 881.82 | 0.516 |
| 640x640x640 | B32T8 | 7242.70 | PT4 | 3051.86 | 0.421 |
| 96x640x320 | B32T4 | 802.64 | PT2 | 418.43 | 0.521 |
| 640x96x320 | B128T8 | 975.60 | PT2 | 423.45 | 0.434 |
| 384x768x512 | B32T8 | 4018.57 | PT4 | 1950.34 | 0.485 |

Changing from naive access to the best single-thread blocked/SIMD configuration gives a descriptive geometric speedup of 13.30x across these shapes. This combines loop order, blocking and vectorization; it does not isolate each technique. At fixed tile 64, eight versus one thread gives 1.96x. Tile/thread winners depend on shape; the smallest square favors one thread. PyTorch is faster than the best custom configuration on 14/14 shapes.

The heuristic finds useful configurations with fewer evaluations than exhaustive and improves over the deliberately single-thread fixed baseline. Random-3 achieves similar aggregate quality; these data do not establish that workload prediction beats equal-budget random search. The large retiming regret and spread show timing instability. An RF claim requires more training shapes and further validation.

These descriptive winners are selected from medians of three trials and have selection bias; the held-out policy table above uses independent retiming. The ratio is >1 only where custom CPU beats PyTorch CPU at the same precision. All raw per-trial medians, quartiles, samples, GFLOPS and correctness errors are retained.

## Artifacts and limitations

[CPU CSV](cpu_results_final/measurements.csv) · [Tuning CSV](cpu_results_final/comparison.csv) · [Kernel plots](cpu_results_final/kernels.png) · [Tuning plots](cpu_results_final/tuning.png) · [Separate architecture panels](cpu_results_final/architectures.png). Vector PDFs share the same filenames.

GPU FP16 and CPU FP32 have different precisions, workload sets and timing protocols. Combined graphs normalize each architecture to its own baseline and make no cross-device speed claim. Device-resident GPU timings exclude host-device transfers. The unified CLI validates both targets; CPU tuning parameters never become GPU parameters.

An initial affinity-bound pilot offered only 1/2 threads; it is retained in cpu_results and excluded from this report. Final data are only cpu_results_final. No historical GPU or CPU measurement files were overwritten. SHA-256 manifest checks verify preservation. New CPU raw files are immutable on rerun.

This educational backend lacks BLAS packing and sophisticated register blocking. Observed wins over naive code are not evidence of beating optimized BLAS. No CPU neural-network backend, ARM support, energy evaluation, bare-metal Windows build or other processor validation is claimed.
