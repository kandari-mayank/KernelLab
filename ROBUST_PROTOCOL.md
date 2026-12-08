# Repeated GPU study protocol

Run from WSL Ubuntu with the existing virtual environment.

```bash
cd /mnt/d/KernelLab
source ~/.venvs/kernellab/bin/activate
python -u robust_benchmark.py gemm
python -u robust_benchmark.py inference
MPLCONFIGDIR=/tmp/kernellab-robust-mpl python analyze_robust.py
python -m unittest discover -v
```

Each stage runs three separate processes with fresh Triton and TorchInductor disk-cache directories. Completed raw trial files are immutable and skipped on rerun. Use a new `--output` directory for a new collection; the supplied analysis reads `robust_results`. The existing forest and all earlier measurement files are inputs only.

The sixteen explicit test shapes in `robust_benchmark.py` are disjoint from all six forest training shapes, all earlier measured GEMM profiles and the previous four inference shapes. The frozen forest is hashed into each raw trial. All workloads use FP16, contiguous inputs and transposed weight views. The largest test matrices occupy much less than 8 GB even with the FP64 correctness reference. Each run processes one shape at a time.

Each process starts with a fresh Triton cache. For each shape, first launch every configuration and record synchronized wall time, including any compilation, module loading and execution. Earlier shapes in that process may have populated reusable cache entries. This is a first-use overhead proxy, not an isolated compiler duration. Warm online selection begins after this common precompilation phase. All policies start with compiled candidates and device-resident inputs. Shared compilation cost is reported separately and is paid even for unused configurations in this experimental setup.

Each policy performs its own correctness and timed GPU trials. Fixed checks one, forest three, random three and exhaustive twelve. Three independently seeded random policies are tested per shape and process; each seed uses the same random subset across shapes. Shape, policy, exhaustive-candidate and scoring orders are randomized; forest candidates retain prediction order. Forest predictions use no held-out timing. The ranking, correctness, CUDA Graph capture, timing and final synchronization contribute to actual tuning wall time. The shape's preparation and common compilation are outside this interval. Raw process launch-to-exit cost is recorded separately for the entire sixteen-shape study, including startup and scoring; it is not attributed to an individual policy.

Execution timing uses the existing seven CUDA event samples of a 32-operation graph replay after warm-up. Each policy chooses by its own timings; a later exhaustive sweep independently retimes all twelve kernels to score every frozen choice. Therefore an exhaustive-selected configuration can have positive regret against the independent minimum. The scores share a reference within each shape/trial and are warm-device measurements, including dispatch and device gaps. These are not CUPTI sums of active-kernel time.

For the already-captured inference replay path, device timing instead uses 21 CUDA-event samples around a single replay, avoiding unsupported nested graph capture. Its short durations have less amortization of event resolution than the other device measurements.

The three inference trials use identical seeded networks and inputs across five paths, with equal FP16 precision and common correctness checks against PyTorch and layer-rounded FP64. PyTorch compile uses the default Inductor mode and fullgraph. KernelLab shares the original parameter storage. The preallocated and graph variants share selected configurations with ordinary KernelLab. CUDA Graph replay uses a persistent device input and output. Changing the input contents is explicitly checked for all paths. Host transfers and external serving queues are outside the experiment.

Cold costs are measured with the CUDA context and tensors already initialized. Eager is its first synchronized forward. Compiled includes its first lazy compilation and forward. KernelLab cold cost adds tuning/preparation and its first forward. Graph cold cost additionally adds measured capture. These stage sums are recorded explicitly; complete fresh-process costs are recorded separately. Subsequent trials use fresh compiler disk directories, but OS/driver caches and GPU power state can persist.

Batch 128 follows batch 32 in each process and benefits from initialized libraries and process caches. Backend preparation order is fixed. Preallocated cold cost reuses the KernelLab preparation/first-forward estimate and omits its small buffer setup; it is not independently measured. Graph preparation totals likewise omit that buffer setup. These are conditional preparation estimates, not isolated fresh-process cold-start comparisons between backends.

Warm forward times have 51 observations per backend per trial after ten warm-ups, with randomized interleaving and a synchronization before and after each call. Host enqueue time ends before completion synchronization, and can itself contain blocking runtime operations. The empty synchronized interval provides a measurement-floor estimate. CPU-only profiler traces list dispatch and allocation operations. These observations and the controlled allocating/preallocated/graph comparisons support attribution but do not uniquely decompose wall time into independent components.

Plots summarize whole-process trial medians. Within-trial timing samples are not independent replications. The GEMM confidence interval is a 10,000-resample bootstrap across sixteen shapes after averaging log speedups over trials and random seeds within shape. It describes sensitivity to this workload set, conditional on one trained model and one laptop. Three trials are too few for precise confidence intervals for inference; the plots show every trial median and the table gives interquartile ranges.

Break-even calls are computed per trial only if measured warm latency improves over eager, using positive extra cold preparation divided by the per-call saving. They are conditional projections, not measured sustained deployment payback. No claim of stable improvement is based solely on an interval within a single trial.
