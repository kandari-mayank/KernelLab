# KernelLab: nine-slide faculty presentation outline

Target: approximately six minutes, followed by the separate two-minute live demonstration. Timings are planned, not a measured speaking rehearsal. Use the linked existing figures; every performance figure comes from saved local experiments.

## Slide 1 — Research question (0:00–0:30)

- Can architecture-specific kernels and limited search improve local ML computation?
- Can those gains survive the cost of tuning and application execution?
- Scope: Ryzen CPU FP32; RTX 5060 GPU FP16; GEMM and a small GPU MLP.
- Claim boundary: an implemented research prototype, not a replacement for optimized libraries.

## Slide 2 — System and contribution (0:30–1:10)

- Unified CLI → target-specific backend → correctness → candidate timing → independent scoring.
- CPU: C++ blocking, SIMD, OpenMP. GPU: Triton tiles, warps, stages and fused activation.
- JSON/CSV evidence → analysis → offline dashboard.
- Established techniques; original contribution is their implementation, integration and auditable evaluation.
- Visual: architecture diagram in FINAL_REPORT.md, section 5.

## Slide 3 — Defensible experiments (1:10–1:55)

- Three process trials; whole shapes excluded from training.
- GPU: six training shapes, sixteen new test shapes, twelve candidates.
- CPU: eight training shapes, six held-out shapes, sixteen candidates.
- FP64/eager numerical references; warm-up, synchronization and independent retiming.
- Separate compilation/preparation, selection wall time, execution and inference wall time.

## Slide 4 — CPU optimization: gains and limits (1:55–2:35)

- Best single-thread blocked/SIMD versus naive: 13.30× descriptive geometric speedup.
- Tile 64, eight versus one thread: 1.96×.
- Best tile/thread settings depend on shape; smallest square favors one thread.
- Optimized PyTorch still wins all fourteen shapes.
- Visual: [CPU kernels](cpu_results_final/kernels.png).

## Slide 5 — Search quality versus effort (2:35–3:20)

- CPU heuristic-3: 2.101× over single-thread fixed; 176 ms versus 1,094 ms exhaustive.
- GPU RF-3: 1.060× over C04; 95% interval 0.984–1.135 includes parity.
- Candidate budgets: 3/16 CPU and 3/12 GPU; not equivalent to total time reduction.
- Paired prediction-vs-random intervals include parity on both targets.
- Visual: [separate architecture panels](cpu_results_final/architectures.png).

## Slide 6 — Kernel speed is not model speed (3:20–4:05)

- Two-layer FP16 MLP: 128 → 256 → 64; batches 32/128; identical weights/inputs.
- Batch 32 device intervals: eager 10.62 us, KernelLab 4.54 us.
- Warm wall medians: eager 164.99 us, KernelLab 183.87 us.
- Python dispatch, allocations, launches and synchronization remain important.
- Visual: [repeated inference](robust_results/inference.png).

## Slide 7 — A stronger graph baseline changes the claim (4:05–4:50)

- Original KernelLab graph replay: 52.91/62.12 us, below eager at both batches.
- Final audit adds graphed PyTorch under matching instrumentation.
- Batch 32: PyTorch 36.09 vs KernelLab 35.86 us; batch 128: 38.48 vs 39.45 us.
- Trial ordering is mixed. Graph replay helps; custom superiority is not established.
- Visual: [matched graphs](final_results/matched_graphs.png).

## Slide 8 — Validity, reproducibility and literature (4:50–5:35)

- One laptop, small shape sets, three trials, uncontrolled power/scheduling.
- Known CPU smoke-test overlap and historical timing differences are disclosed.
- No direct FP32 CPU/FP16 GPU speed ratio; transfers excluded.
- Hash-preserved evidence; source/version/flag/seed manifest; 17 tests plus browser checks.
- Literature: Goto/van de Geijn; Triton; TVM; Breiman; random search; official CUDA Graph documentation. Full verified references in the report.

## Slide 9 — Conclusions and next steps (5:35–6:10)

- Working CPU/GPU experiment pipeline with actual correctness and timing evidence.
- Optimizing naive code is easier than beating a strong library baseline.
- Prediction is not proven better than random-3 on this dataset.
- End-to-end optimization requires a matched runtime baseline.
- Future work: stronger CPU kernels, more shapes, isolated sessions and equivalent-precision studies. None is claimed complete.

Transition to demonstration: “We will now trace a displayed result to its raw evidence, then execute the small inference workload locally.” The MLP has seeded weights and serves as an inference benchmark, not a trained classifier; the trained Random Forest predicts kernel latency.
