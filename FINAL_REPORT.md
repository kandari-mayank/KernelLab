# KernelLab: Architecture-Aware ML Kernel Optimization

Postgraduate SAT research prototype · final evaluation

## 1. Abstract

KernelLab investigates how kernel configuration, search effort and runtime overhead affect local machine-learning computation. The prototype implements tiled FP16 NVIDIA kernels in Triton and FP32 x86 kernels in C++ with compiler SIMD and OpenMP. It combines numerical validation, workload-dependent configuration selection, repeated timing, inference experiments and an offline evidence dashboard. Evaluation uses an RTX 5060 Laptop GPU and an AMD Ryzen 7 250 through WSL2. Sixteen unseen GPU matrix shapes and six held-out CPU shapes are evaluated across three process trials. GPU Random Forest top-3 selection achieves a geometric execution speedup of 1.060 over fixed C04, with a shape-bootstrap interval of 0.984–1.135. CPU heuristic top-3 achieves 2.101 over a deliberately single-thread fixed baseline, but neither predictor establishes superiority over equal-budget random search. Custom CPU kernels improve substantially over naive multiplication while remaining slower than optimized PyTorch on all fourteen CPU workloads. CUDA Graph replay reduces the measured host-launch burden of a small GPU MLP; a final matched-graph comparison does not establish a consistent KernelLab advantage over graphed PyTorch. The contribution is an implemented and auditable experimental framework, not a novel compiler, learning algorithm or universally faster library. Historical measurements are preserved, and compilation, tuning, execution and inference costs are distinguished.

## 2. Introduction and motivation

Matrix multiplication is central to linear neural-network layers, but a mathematically identical operation can execute differently depending on data layout, tile dimensions, parallelism and runtime invocation. A useful optimization must preserve numerical behavior, fit the target hardware and justify its preparation cost. A fast isolated kernel may still produce disappointing application latency when framework dispatch and launch costs dominate.

KernelLab provides a small local environment in which these effects can be observed rather than assumed. The project evolved from a four-shape GPU demonstration into separate CPU/GPU studies and a two-layer inference experiment. Earlier exploratory snapshots remain available, but the repeated studies and final fairness check govern this report's conclusions. The limited scope makes the implementation inspectable and reproducible within a postgraduate project.

## 3. Problem statement

For row dimensions M, output dimensions N and reduction dimensions K, compute C = AB, where A is M×K and B is K×N. For a target-specific configuration set C_arch, the optimization problem is to select a valid configuration with low execution latency while limiting selection cost. GPU fusion additionally computes ReLU(AB + bias).

The research questions are:

1. How do blocking, SIMD, threads, GPU tiles, warps and stages influence measured execution?
2. Can a small shortlist recover useful configurations on shapes excluded from training?
3. Does prediction improve upon equal-budget random selection?
4. When do kernel improvements translate into warm inference improvements?

Execution speedup is t_fixed / t_selected. Selection regret is 100(t_selected / t_independent_min − 1). GEMM throughput is 2MNK / (1000 × latency_us) GFLOPS, counting a multiply-add as two operations. Throughput is derived from measured time; it is not a hardware peak or utilization measurement. For repeated studies, each shape contributes equally to aggregate log speedup.

CPU and GPU experiments use different precisions and workload sets. This project therefore compares optimization techniques within each architecture and does not report a direct CPU/GPU speed ratio.

## 4. Related work and literature

Cache-aware GEMM and carefully engineered inner kernels are established techniques. Goto and van de Geijn describe the relationship between memory hierarchy, packed operands and high-performance multiplication [1]. KernelLab's CPU backend is deliberately simpler: it does not implement their sophisticated packing and microkernel design. Its gap to optimized PyTorch is consistent with that implementation difference, although the experiment does not isolate the contribution of each missing technique.

Triton provides tiled programming abstractions and compiler support for neural-network computation [2]. Its official matrix-multiplication tutorial demonstrates blocked operations, pointer arithmetic and configuration tuning [3]. KernelLab follows this established programming approach, adding project-specific configuration sets, stride handling, fused bias/ReLU, validation and measurement workflows. It does not claim to invent tiled GPU GEMM.

TVM demonstrates joint graph-level and operator-level compilation and learning-based exploration of optimization choices [4]. KernelLab uses a substantially narrower scope: fixed handwritten kernel families and a small configuration selector. Breiman's Random Forest framework motivates the bootstrap-tree predictor [5]; KernelLab implements a compact NumPy regression forest rather than a new statistical model. Random search is an important optimization baseline, as emphasized by Bergstra and Bengio [6]. Their hyperparameter results are not evidence that random search must win here; they justify testing an equal-budget alternative.

CUDA Graphs reduce repeated work-submission overhead by replaying captured operations [7]. PyTorch's compilation stack introduces graph capture and generated execution through components including TorchDynamo and TorchInductor [8]. KernelLab evaluates these existing mechanisms on one small MLP, without generalizing its observations to the full PyTorch ecosystem.

**Original project work:** the integrated local CPU/GPU prototype, custom kernel implementations and wrappers, explicit configuration searches, whole-shape evaluation, independent retiming, correctness checks, overhead experiments, artifact preservation and dashboard. **Established techniques:** blocking, SIMD, OpenMP, Triton tiled GEMM, fusion, Random Forests, nearest-neighbor selection, random search, bootstrap summaries and CUDA Graphs. No algorithmic novelty or state-of-the-art performance claim is made.

## 5. System architecture

```mermaid
flowchart TD
    CLI[Unified CLI: target, shape, strategy] --> CPU[CPU FP32: C++ / SIMD / OpenMP]
    CLI --> GPU[NVIDIA FP16: Triton]
    CPU --> V[Numerical reference checks]
    GPU --> V
    V --> T[Candidate timing and selection]
    T --> S[Independent score sweep]
    GPU --> M[MLP: eager / compiled / KernelLab / graphs]
    S --> A[Preserved JSON and CSV evidence]
    M --> A
    A --> R[Analysis, report and manifest]
    A --> D[Offline dashboard: saved measurements]
```

`kernellab.py` is the common execution entry point. CPU parameters are tile size and thread count; GPU parameters are three tile dimensions, warps and pipeline stages. `cpu_backend.py` validates tensor layout, dimensions and output aliasing before entering the standalone native library. `real_benchmark.py` owns GPU kernels. `inference_benchmark.py` supplies reusable inference preparation and validation. Repeated experiments live in `cpu_experiment.py` and `robust_benchmark.py`.

The browser displays saved evidence and an explicitly synthetic demo. It does not execute native kernels. Architecture-aware means distinct implementation/configuration spaces for the detected targets; it does not mean that the predictor learns portability across hardware or automatically chooses a device.

## 6. CPU optimization methodology

The naive implementation uses i-j-k multiplication. The optimized implementation blocks the output and reduction dimensions, uses an i-k-j inner order to traverse contiguous columns, and applies `omp simd` to independent column updates. OpenMP distributes distinct output tiles with a static schedule, avoiding cross-thread writes to the same output element. Output initialization is included in native execution time.

Tiles are 16, 32, 64 and 128; requested thread counts are 1, 2, 4 and 8. This yields sixteen custom configurations, supplemented by the naive reference and PyTorch at each thread count. GCC 13.3 compiles with `-O3 -std=c++17 -march=x86-64-v3 -fopenmp -ffp-contract=fast`. No fast-math flag is used. The compiler report confirms 32-byte vectorization; AVX-512 capability is detected but not explicitly targeted by the custom build. PyTorch reports an MKL-enabled build and AVX-512 CPU capability, so the comparison is against its available optimized implementation, not an ISA-matched ablation.

Every measured configuration is checked against a PyTorch FP64 product with atol 5×10^-4 and rtol 10^-4. Inputs are seeded, FP32 and contiguous. NaN-filled output detects missing writes. Two additional warm-ups precede a pilot measurement. Seven timed batches target approximately five milliseconds each, capped at 64 calls. The median and quartiles of per-call batch averages are retained. Very slow kernels need only one call per batch; very short ones can reach the cap before five milliseconds.

Native steady-clock timing excludes Python/ctypes dispatch. PyTorch uses preallocated output and a Python timing loop, so its dispatch overhead remains included. This small asymmetry is disclosed rather than treated as equivalent kernel-only instrumentation. PyTorch intra-op threads match the requested count; inter-op threads are one. OpenMP dynamic teams are disabled; final processes use OMP_PROC_BIND=false, OMP_WAIT_POLICY=PASSIVE and MKL_DYNAMIC=FALSE. An affinity-bound pilot that inadvertently exposed only two CPUs to the wrapper is retained separately and excluded.

## 7. GPU optimization methodology

The Triton kernel assigns a program instance to an output tile, iterates over K tiles, accumulates in FP32 and stores FP16. Masks handle boundary tiles. Explicit B strides support contiguous and transposed weight layouts. Twelve configurations vary BM/BN/BK, four or eight warps, and two or three stages. The fused kernel adds bias and applies ReLU before the FP16 store.

Modern experiments check against both eager FP16 PyTorch and an FP64 product rounded to FP16. The high-precision criterion is atol 0.002 and rtol 0.0011; the inference helper's eager comparison uses atol=rtol=0.02. The historical quick sweep used a looser eager criterion, so its zero observed errors do not imply universal bitwise equivalence. Layer-rounded FP64 references model the intermediate FP16 rounding in the MLP. Changed-input checks verify that prepared execution consumes new values.

The repeated GEMM experiment first invokes all twelve configurations for each shape. Synchronized first-use wall times include any JIT compilation, module loading and execution. Each process starts with fresh compiler disk directories, but earlier shapes can populate reusable entries and driver/OS caches persist. Policy evaluation then uses the same warm compilation state. First-use overhead is reported separately, not divided arbitrarily among policies.

Warm device intervals use seven CUDA-event observations of a captured graph containing 32 operations, divided by 32. Warm-up and synchronization precede measurement. These intervals include device gaps and are not CUPTI sums of active-kernel time. A later shuffled full sweep scores choices frozen by each policy's own timing. Historical and repeated datasets have distinct timing protocols and are never pooled as if identical.

## 8. Automatic kernel configuration selection

The GPU predictor uses forty bootstrap CART regression trees for log latency, with depth capped at nine. Features include log2(M,N,K), dtype/layout indicators, tile dimensions, warps, stages and estimated tile counts. Its 144 training rows cover six complete shapes, two layouts and twelve configurations. Dtype is constant FP16 in this dataset: including a dtype feature provides no evidence of generalization to other precisions. Whole-shape validation excludes every layout/configuration of the held-out shape.

The final repeated GPU evaluation uses sixteen shapes absent from those training shapes and earlier measured profiles. The forest is frozen and its hash is stored in each trial. RF top-3 ranks without held-out timings, then actually tests its three candidates. Fixed tests C04; random-3 samples without replacement; exhaustive tests all twelve.

CPU uses eight training shapes and six disjoint test shapes. Given the small training set, CPU RF was deferred. The reproducible heuristic averages per-configuration log latency across the three nearest training shapes in log2 dimension space. Fixed is B64T1, deliberately a single-thread baseline. Predictive and random searches evaluate three configurations; exhaustive evaluates sixteen. CPU gains over this baseline cannot establish superiority over a strong multithreaded fixed configuration.

Both studies use three process trials and three random seeds per trial, derived as 1000×trial + {11,29,47}. A given random seed repeats its subset across shapes. This samples search variation but limits independence. Shape and policy order are shuffled. GPU forest candidates retain predicted order. CPU training collection completes before test evaluation. Data-integrity tests reconstruct shortlists and verify scores from independent measurements.

The final paired comparison computes log(random latency / predictive latency) within each shape/trial, averages random seeds, then trials, and bootstraps complete shapes. Values greater than one favor prediction. This addresses the predictive-versus-random question directly rather than inferring it from separate intervals against fixed.

## 9. Experimental setup

| Item | Observed setup |
| --- | --- |
| CPU | AMD Ryzen 7 250 w/ Radeon 780M Graphics; eight logical CPUs exposed; reported topology four cores/two threads |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU; 8151 MiB; compute capability 12.0 |
| Runtime | Windows 11 host; WSL2 Ubuntu 24.04.4; Linux 6.18.58.1-microsoft-standard-WSL2 |
| Software | Python 3.12.3; PyTorch 2.11.0+cu128; CUDA build 12.8; Triton 3.6.0 |
| Analysis/compiler | NumPy 2.5.5; Matplotlib 3.11.2; GCC 13.3.0; NVIDIA driver 610.88 |
| Memory | 24 GB host RAM specified by the user; current guest memory and GPU capacity recorded in the manifest |
| Seeds | Inputs/forest/bootstrap: 43; CPU order: 43+trial; GPU order: 900+trial; inference order: 1300+trial |

The CPU study contains 882 full-sweep rows: 14 shapes × 21 implementations/settings × 3 trials. There are 108 CPU policy comparisons. The repeated GPU study contains 576 independent configuration scores and 288 policy comparisons. The MLP is Linear(128,256,bias), ReLU, Linear(256,64,no bias), evaluated at batches 32 and 128. Timing trials reuse seeded inputs/weights rather than sampling a population of networks.

The original repeated inference study records 51 interleaved synchronized forwards per backend after ten warm-ups. A final fairness check adds three independent processes comparing **both** implementations with CUDA Graph replay, using 101 interleaved synchronized observations per backend and identical weights/inputs within each comparison. Its matching event protocol repeats 32 graph launches without nested capture; Python enqueue gaps can remain. The warm wall metric is the primary matched result.

No new GEMM sweep was needed for Phase 5. The matched graph experiment fills the only additional baseline gap identified as necessary to the final inference conclusion. All older experimental artifacts are protected by a SHA-256 manifest.

## 10. Results and graphical analysis

### 10.1 Held-out execution quality and search cost

| Target / policy | Candidates | Geometric speedup vs fixed | 95% shape-bootstrap interval | Median tuning wall ms |
| --- | ---: | ---: | --- | ---: |
| CPU fixed | 1 | 1.000 | 1.000–1.000 | 64.13 |
| CPU heuristic-3 | 3 | 2.101 | 1.680–2.640 | 176.19 |
| CPU random-3 | 3 | 2.138 | 1.581–2.733 | 188.91 |
| CPU exhaustive | 16 | 2.180 | 1.594–2.856 | 1094.32 |
| GPU fixed | 1 | 1.000 | 1.000–1.000 | 14.84 |
| GPU RF-3 | 3 | 1.060 | 0.984–1.135 | 47.70 |
| GPU random-3 | 3 | 1.014 | 0.977–1.044 | 47.02 |
| GPU exhaustive | 12 | 1.098 | 1.032–1.166 | 187.05 |

The intervals resample shapes 10,000 times after combining trials/seeds within shape. They describe sensitivity to this selected workload set, conditional on one laptop and trained model. They do not quantify every source of population uncertainty. GPU RF's interval includes parity with C04. CPU improvement is substantial against its single-thread baseline, but a weak fixed reference explains part of the gain.

Paired random/predictive execution ratios are **0.982 (0.882–1.090)** on CPU and **1.046 (0.979–1.118)** on GPU. Both intervals include one. Therefore neither study establishes predictive superiority over equal-budget random-3.

RF evaluates 75% fewer GPU candidates than exhaustive; CPU heuristic evaluates 81.25% fewer. Ratios of pooled median tuning walls suggest approximately 74.5% and 83.9% lower warm selection costs respectively. These are descriptive ratios, not paired causal estimates or cold-start reductions. CPU compilation took approximately 2.55 s for library plus self-test executable. GPU shared first-use costs summed to a median 3040.57 ms per shape, including loading/execution and potential reuse. Offline training collection is additional. Fixed's one validation/timing evaluation is not necessary deployment search.

![Separate within-architecture speedups and uncertainty](cpu_results_final/architectures.png)

*Figure 1. Different precisions, workloads and baseline configurations; the panels do not compare absolute CPU/GPU speed.*

![CPU configuration and PyTorch results](cpu_results_final/kernels.png)

*Figure 2. CPU thread scaling depends on tile size. Descriptive custom winners lose to the best measured PyTorch thread setting on all fourteen shapes.*

### 10.2 Latency, throughput and successes/failures

Across CPU shapes, changing naive access to the best single-thread blocked/SIMD configuration yields a descriptive geometric speedup of 13.30. This combines loop order, blocking and SIMD; there is no ablation that attributes a separate factor to each. At tile 64, eight versus one thread gives 1.96 geometric speedup. The smallest square favors one thread, illustrating parallel overhead.

At CPU 512³, the best descriptive custom configuration is B128T4 at 3401.60 us, approximately 78.9 GFLOPS. PyTorch's best measured setting is eight threads at 1751.57 us, approximately 153.3 GFLOPS. At CPU 128³, the custom winner B128T1 takes 164.76 us while PyTorch one thread takes 48.36 us. Custom optimization improves naive code but does not beat the optimized library.

As a GPU throughput example, C04 at 1280³ in repeated trial 0 measures 149.790 us, equivalent to approximately 28,001 GFLOPS. This is a single observed configuration/trial, not an aggregate headline. GPU RF also loses to fixed on some shapes; the per-shape plot reveals losses on small workloads and the 256×1024×768 rectangle. Tuning can choose a noisy winner: median independent-scoring regret is 6.61% for GPU RF and 5.74% for GPU exhaustive; CPU heuristic/exhaustive regret is 19.83%/22.34%. Exhaustive explores all candidates but does not guarantee the fastest result in a later measurement.

The historical fused-layer experiment at M=128,N=256,K=128 reports 2.661 us fused, 5.757 us unfused and 3.840 us PyTorch. This is a useful observed fusion success, but is a single-run device experiment with slightly different intermediate rounding in the unfused path. It is not pooled with repeated inference evidence.

Complete per-trial latency and derived throughput are in [kernel_execution.csv](final_results/kernel_execution.csv); real selection costs/counts are in [policy_trials.csv](final_results/policy_trials.csv). CPU PyTorch baselines share CPU workloads/precision. The repeated sixteen-shape GPU GEMM study lacks matched PyTorch timings; no BLAS-superiority claim is made for that dataset. GPU PyTorch comparisons instead use the documented fused-layer and inference experiments.

### 10.3 Faster kernels versus application latency

| Backend | Batch 32 warm forward us | Batch 128 warm forward us |
| --- | ---: | ---: |
| PyTorch eager | 164.99 | 178.20 |
| PyTorch default compile | 273.72 | 330.82 |
| KernelLab allocating | 183.87 | 169.23 |
| KernelLab preallocated | 146.24 | 197.66 |
| KernelLab graph replay | 52.91 | 62.12 |

Values are medians of three process medians in the original repeated study. Corresponding graph-amortized device intervals for eager and allocating KernelLab are 10.62/4.54 us at batch 32 and 6.62/4.98 us at batch 128. Shorter device intervals therefore do not ensure lower synchronized wall latency. Each forward also invokes Python/framework logic, creates views or buffers, submits kernels, and waits for completion. These costs and their interactions can exceed the arithmetic time. They should not be estimated by subtracting unrelated timing protocols as if all components were independently measured.

CPU profiler observations show two output allocations for ordinary KernelLab; preallocation removes them but retains dispatch. Its inconsistent benefit suggests allocation alone is not the complete explanation. KernelLab graph replay lowers host enqueue medians from roughly 134/140 us to 21/23 us. Default compilation reduced some device intervals but increased warm wall latency here. This describes this tiny MLP and mode, not all compiled PyTorch workloads.

![Repeated inference trial medians](robust_results/inference.png)

*Figure 3. Every point is a process median. Three trials are insufficient for a precise inference confidence interval.*

### 10.4 Final matched-graph fairness check

| Batch | PyTorch graph median us | KernelLab graph median us | PyTorch/KernelLab ratios in three trials |
| --- | ---: | ---: | --- |
| 32 | 36.09 | 35.86 | 0.938, 1.006, 1.001 |
| 128 | 38.48 | 39.45 | 0.926, 1.092, 0.975 |

![Matched graph replay results](final_results/matched_graphs.png)

*Figure 4. Both backends use CUDA Graph replay, identical resident inputs/weights and matching wall-time instrumentation. These new trials are not pooled with Figure 3.*

Ordering changes across trials. The near-equal batch-32 medians are not a defensible improvement claim. Graph replay is effective at avoiding repeated launch overhead, but the earlier comparison against eager PyTorch does not demonstrate that KernelLab beats equivalently graphed PyTorch. This fairness check strengthens the conclusion by narrowing it.

### 10.5 Preparation and break-even

In the original repeated study, batch-32 median first-use/preparation costs were 333.67 ms eager, 3460.22 ms compiled, 2013.21 ms KernelLab and 2015.08 ms KernelLab plus capture. Batch-128 values were 0.85, 775.62, 1138.78 and 1139.93 ms. CUDA context/input initialization had already occurred; batch 128 followed batch 32 and benefited from process caches. KernelLab and graph figures combine stages, and omit small preallocated-buffer setup. These are conditional preparation estimates, not isolated process-cold comparisons.

For a positive observed warm saving Δt, projected break-even is max(0, extra preparation)/Δt. Earlier graph-versus-eager trials yield about 12,373–21,638 calls at batch 32 and 5,491–11,592 at batch 128. Compiled execution has no positive warm saving in those trials, so no break-even is reported. These projections are not measured deployment payback. They do not apply to the new matched-graph comparison, which shows no stable custom advantage.

## 11. Discussion and limitations

The main inference is that optimization success is baseline- and workload-dependent. CPU blocking and parallelism help naive code; they do not make this educational kernel competitive with MKL-backed PyTorch. Limited search can improve a fixed configuration, but the evidence does not favor prediction over random selection. Graph replay improves a launch-bound pipeline, but that benefit is available to the optimized reference too.

Internal validity is constrained by three trials, timing jitter, uncontrolled boost/thermals, host scheduling and a brief smoke-test overlap during the first final CPU trial. Random subsets repeat across shapes within a seed. CPU and GPU data use one seeded input distribution; changing input values is validated but numerical stress across arbitrary magnitudes is not established. CPU native and PyTorch timing have a dispatch asymmetry. CUPTI GPU activity was unavailable, so attribution is based on events, CPU traces and controlled path changes rather than a complete kernel timeline.

External validity is limited to one laptop, one CPU/GPU pair, small fixed configuration spaces, one GPU precision, one CPU precision and a two-layer MLP. Neither training set supports broad architecture-transfer claims. The GPU forest predicts GEMM costs and is also used to shortlist fused-layer candidates; there is no separately trained fused cost model. Data are resident; transfers, serving queues, dynamic batches and real application preprocessing are excluded. CPU neural-network inference, native Windows CPU builds, energy and portability to another machine are unverified.

Measurement provenance also has limits. Historical files preserve results and some environment/model metadata, but do not all include collection-time hashes of every source file. The final manifest records current audited sources and hashes the historical artifacts; it cannot retroactively prove a complete historical source snapshot. A fresh run may change winners and should use a new directory.

## 12. Future work

Priorities are additional disjoint training/test shapes, isolated sessions with recorded power conditions, paired replication across days, and stronger fixed/matched-reference baselines. CPU work could add operand packing and register blocking before introducing a learned CPU predictor. Inference work could profile compatible GPU activity, measure complete fresh-process startup, include transfers and vary model size. Equivalent-precision cross-device evaluation would require a new controlled design rather than reinterpreting existing FP32/FP16 results. These are future investigations, not completed features.

## 13. Conclusion

KernelLab is a working cross-architecture kernel experimentation prototype with numerical checks, measured configuration search, whole-shape evaluation, inference integration and reproducible reporting. Its results establish local gains over selected baselines while exposing important failures: custom CPU kernels lose to PyTorch, prediction does not reliably beat random-3, and custom graph inference does not consistently beat graphed PyTorch. The defensible contribution is a transparent implementation and evaluation workflow that separates these outcomes, preserves contradictory evidence and avoids equating fewer candidates with lower total optimization cost.

## 14. References

External references were checked on 30 November 2026 using publisher, author/institutional or official project sources. No external performance number is used as a KernelLab result.

1. Kazushige Goto and Robert A. van de Geijn. 2008. *Anatomy of High-Performance Matrix Multiplication*. ACM Transactions on Mathematical Software 34(3), Article 12. [Author manuscript](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_final.pdf); [institutional publication listing](https://www.cs.utexas.edu/~flame/laff/pfhp/week3-goto.html). DOI: 10.1145/1356052.1356053. The ACM landing page returned HTTP 403 during verification; author/institutional sources were accessible.
2. Philippe Tillet, H. T. Kung and David Cox. 2019. *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*. MAPL '19. [Author paper](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf). DOI: 10.1145/3315508.3329973.
3. Triton project. *Matrix Multiplication*. [Official tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html). Living documentation; accessed 30 November 2026.
4. Tianqi Chen et al. 2018. *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*. OSDI 18, pp. 578–594. [USENIX paper page and full author list](https://www.usenix.org/conference/osdi18/presentation/chen).
5. Leo Breiman. 2001. *Random Forests*. Machine Learning 45, pp. 5–32. [Publisher](https://link.springer.com/article/10.1023/A:1010933404324). DOI: 10.1023/A:1010933404324.
6. James Bergstra and Yoshua Bengio. 2012. *Random Search for Hyper-Parameter Optimization*. Journal of Machine Learning Research 13(10), pp. 281–305. [Journal publication](https://jmlr.org/papers/v13/bergstra12a.html).
7. Vinh Nguyen et al. 2021. *Accelerating PyTorch with CUDA Graphs*. [Official PyTorch article](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/), 26 October 2021; page also records a later update.
8. PyTorch project. *PyTorch 2.x*. [Official compilation-stack overview](https://docs.pytorch.org/get-started/pytorch-2.0/). Used for architecture background, not as a current hardware-support matrix.

Project evidence: [audit](AUDIT.md), [CPU methodology](CPU_RESULTS.md), [GPU protocol](ROBUST_PROTOCOL.md), [final derived tables](final_results/summary.json), [reproducibility manifest](final_results/reproducibility.json), [progress log](PROGRESS.md).
