# Repeated GPU evaluation: 2026-11-30

**Phase 4 CPU extension:** [CPU_RESULTS.md](CPU_RESULTS.md) reports the new standalone C++ FP32 backend on the Ryzen 7 250. Its heuristic top-3 gives 2.101x versus fixed B64T1 (95% shape-bootstrap interval 1.680–2.640), with 3 candidates and 176.19 ms median tuning, versus exhaustive's 16 candidates and 1094.32 ms. Random-3 has similar quality; no predictive superiority is claimed. PyTorch CPU beats the best custom backend on all 14 measured shapes. [Combined architecture panels](cpu_results_final/architectures.png) normalize each study to its own baseline; CPU FP32 and GPU FP16 are not directly compared. All original GPU measurements and conclusions below remain intact.

The repeated study does not establish that Random Forest top-3 reliably beats fixed tuning. CUDA Graph replay consistently reduced warm inference latency in these experiments; ordinary KernelLab and allocation removal had mixed outcomes. All new measurements were collected locally on the NVIDIA RTX 5060 Laptop GPU through WSL2. Earlier measurement files are preserved.

## Methods and correctness

The frozen forest was trained on six complete matrix shapes. Sixteen previously unseen shapes span small, medium and large square and rectangular FP16 GEMMs, including 48 cubed, 1280 cubed and 2048 x 1024 x 768. No test-shape measurements enter training or prediction. Three separate worker processes use fresh compiler disk directories. Each tests all 12 configurations against PyTorch and a rounded FP64 reference before reporting them: 576 shape/configuration/trial checks, plus policy-specific correctness checks. No tested configuration failed correctness. Existing partial-tile and fused-kernel tests also cover boundary behavior.

Each policy performs its own real candidate evaluations. Choices are frozen before a separate, randomly ordered score sweep; selection and reported minima therefore use different measurements. Three random seeds per trial provide nine random subsets across the study. Every shape has equal weight. Confidence intervals bootstrap entire shapes after averaging log speedups within shape; they are conditional on this trained model and laptop, not evidence of generalization to other hardware. Full definitions and commands: [protocol](ROBUST_PROTOCOL.md).

## Held-out kernel selection

| Policy | Candidates per selection | Execution speedup vs C04 | 95% shape-bootstrap interval | Median tuning wall ms (IQR) | Median regret % |
| --- | ---: | ---: | --- | --- | ---: |
| Fixed C04 | 1 | 1.000 | 1.000–1.000 | 14.84 (10.78–21.67) | 20.42 |
| RF top-3 | 3 | 1.060 | 0.984–1.135 | 47.70 (36.77–65.19) | 6.61 |
| Random-3 | 3 | 1.014 | 0.977–1.044 | 47.02 (36.29–80.91) | 12.32 |
| Exhaustive | 12 | 1.098 | 1.032–1.166 | 187.05 (140.24–283.20) | 5.74 |

These are geometric execution speedups and descriptive pooled tuning-time/regret summaries. Positive exhaustive regret is possible because the independent scoring sweep can rank candidates differently. RF and random intervals include parity; no reliable RF advantage over fixed or random is claimed. Per-shape plots expose losses as well as wins.

Three versus twelve is a 75% candidate-count reduction. Actual warm tuning medians were 47.70 versus 187.05 ms; these measured times include prediction, correctness, graph capture, profiling and synchronization. Fixed's one evaluation is validation/timing overhead, not a required deployment search. All methods share precompilation, excluded from these wall times. The median sum of per-configuration first-launch costs was 3040.57 ms per shape, including any JIT, loading and execution. It is not a pure compilation measurement or a per-policy cold tuning comparison. Raw files separately retain first-launch, candidate timing, complete selection wall time and whole-process elapsed time.

[Per-trial comparison CSV](robust_results/comparison.csv) · [Tuning PNG](robust_results/tuning.png) · [Vector PDF](robust_results/tuning.pdf)

## Inference overhead

The two-layer FP16 MLP is 128 → 256 → 64, with bias/ReLU on the first layer. Every backend uses identical weights and inputs in each trial and the same correctness tolerances. Both original and changed input contents pass. PyTorch compile uses default Inductor with fullgraph. Timings include 51 randomly interleaved synchronized forwards after ten warm-ups per backend, in each of three independent processes. Values below are medians of process medians, with their IQR in parentheses, in microseconds.

| Backend | Batch 32 warm end-to-end | Batch 128 warm end-to-end | Batch 32 device interval | Batch 128 device interval |
| --- | --- | --- | ---: | ---: |
| PyTorch eager | 164.99 (158.60–182.14) | 178.20 (157.99–230.75) | 10.62 | 6.62 |
| torch.compile | 273.72 (265.06–324.52) | 330.82 (288.43–464.36) | 5.03 | 5.52 |
| KernelLab | 183.87 (164.19–197.98) | 169.23 (156.26–200.69) | 4.54 | 4.98 |
| KernelLab preallocated | 146.24 (145.54–171.55) | 197.66 (168.60–207.04) | 4.52 | 5.67 |
| KernelLab graph replay | 52.91 (51.12–58.36) | 62.12 (55.35–68.99) | See caveat | See caveat |

Device intervals for the first four paths use a 32-forward graph to amortize dispatch. Replay's separately recorded single-replay CUDA-event intervals were 23.39 and 19.81 us; event resolution and host enqueue gaps are less amortized, so they are not an apples-to-apples kernel-only comparison. CUPTI active-kernel timelines were unavailable. All device numbers include device gaps and are not sums of kernel-active time.

CPU profiler records show allocating KernelLab issuing two output allocations per forward, while preallocation removes those allocations but retains Python launch and weight-view dispatch. Allocation removal alone did not consistently improve latency. Graph replay reduced median host enqueue from roughly 134/140 us for KernelLab to 21/23 us at batches 32/128. Its warm forward was faster than eager in all three trials at both batches. Empty synchronization intervals were about 4.6–5.0 us. Together these observations support host dispatch and repeated launches as important overhead sources, but do not uniquely separate their contributions. Profiler probes are diagnostic and excluded from timed loops.

Compiled inference had short device intervals but slower warm synchronized forwards in every trial. This is a result for this small MLP, default compile mode and environment; it is not a general conclusion about torch.compile.

## Preparation and conditional break-even

| Backend | Batch 32 median first-use/preparation ms | Batch 128 median first-use/preparation ms |
| --- | ---: | ---: |
| Eager first forward | 333.67 | 0.85 |
| Compiled first forward, including compilation | 3460.22 | 775.62 |
| KernelLab tuning/preparation plus first forward | 2013.21 | 1138.78 |
| KernelLab plus graph capture | 2015.08 | 1139.93 |

The CUDA context and input tensors were already initialized. Batch 128 follows batch 32, and preparation order is fixed, so library/cache state differs. Graph totals sum measured KernelLab preparation, first forward and capture, but omit small preallocated-buffer setup. Preallocated cold cost reuses the KernelLab estimate. These are conditional preparation costs, not isolated cold-process comparisons.

For each trial with positive warm savings, projected break-even is extra preparation cost divided by per-call latency saving. Graph replay gives approximately 12,373–21,638 calls at batch 32 and 5,491–11,592 at batch 128. Compiled has no break-even in these trials because it has no positive warm advantage. Other backends' conditional values and nulls are retained in [summary JSON](robust_results/summary.json). These projections do not measure sustained deployment payback.

[Inference PNG](robust_results/inference.png) · [Vector PDF](robust_results/inference.pdf)

## Limits and conclusions

One 8 GB laptop GPU, three process trials, one frozen forest trained on only six shapes, one dtype/layout in this new GEMM test set, and a small two-layer MLP limit the conclusions. Input values and weights are seeded; trials repeat timing rather than training new models. Driver caches, thermal/power state and other Windows activity are uncontrolled. Random subsets repeat across shapes within each seed. Three inference trials are insufficient for precise population confidence intervals; plots show every trial median. CUDA Graph replay requires stable resident buffers and compatible shapes. Host transfers, serving queues and larger models are untested. Fully isolated per-backend cold-start timing and CUPTI kernel attribution remain unverified.

The strongest observed improvement is warm graph replay for this resident-input MLP. The selector reduces candidate effort but still needs broader training and evaluation before a general performance claim. No new architecture or CPU optimization was undertaken.

---

## Historical four-shape snapshot (original experiment)

The following section describes the earlier nearest-neighbor replay, not the new Random Forest evaluation.

### Held-out FP16 kernel selection on the RTX 5060 Laptop GPU

The top-3 selector beat fixed C04 on all four workloads and recovered the fastest measured configuration on three. Across equally weighted shapes, its geometric-mean execution speedup over C04 was **1.1968×**. Its geometric-mean latency was **1.0356×** the exhaustive best. These results come from one quick GPU sweep. [Source measurements](measurements.csv) · [Fold-level results](comparison.csv) · [Latency plot](comparison.png)

| Held-out M × N × K | Predicted order | Fixed C04 (µs) | Best of shortlist (µs) | Exhaustive best (µs) |
| --- | --- | ---: | ---: | ---: |
| 256 × 256 × 256 | C05, C09, C11 | 14.02 | C09 · 11.05 | C09 · 11.05 |
| 512 × 512 × 512 | C09, C07, C04 | 23.76 | C09 · 20.56 | C05 · 17.88 |
| 512 × 2048 × 512 | C09, C07, C05 | 53.01 | C07 · 43.33 | C07 · 43.33 |
| 1024 × 1024 × 1024 | C09, C05, C07 | 84.41 | C09 · 73.81 | C09 · 73.81 |

The largest miss was 512³. Training on the other shapes put C05 outside the shortlist. The selected C09 took 15.03% longer than C05, though it still beat C04.

## What was evaluated

Each fold held out all 12 rows for one shape. The existing three-neighbor model used only the other three shapes on the same GPU and at the same precision. It ranked configurations by a distance-weighted average of their log latency relative to PyTorch on the training shapes. Distance was Euclidean in log₂(M), log₂(N), log₂(K). The shortlist was frozen before consulting any held-out timing or configuration availability. The held-out measurements then supplied the fastest shortlisted kernel, fixed C04 latency and the minimum across all 12 kernels.

| Strategy | Configurations evaluated per held-out shape | Across four folds |
| --- | ---: | ---: |
| Fixed C04 | 1 | 4 |
| Predicted top-3 | 3 | 12 |
| Exhaustive | 12 | 48 |

Fixed C04 requires no search. Its count of one represents the configuration whose execution is evaluated. The offline replay uses 36 fewer candidate evaluations for top-3 than exhaustive, a **75% reduction in candidate count**. All 48 measurements were collected for the original sweep. Each fold used 36 other-shape measurements for training. Elapsed tuning time, including JIT compilation and profiling overhead, was not measured.

The same held-out timings were used to choose and report each minimum. A fresh run could change close rankings. Four shapes, one GPU and one sweep provide limited evidence about generalization or run-to-run variability.
