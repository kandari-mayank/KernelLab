# KernelLab — one-page project summary

**Project:** Architecture-Aware ML Kernel Optimization · postgraduate SAT prototype

**Objective.** Investigate whether hardware-specific kernel configuration and limited search improve computation, and whether isolated kernel gains survive application overhead. The evaluated targets are an AMD Ryzen 7 250 CPU and NVIDIA RTX 5060 Laptop GPU through Windows 11/WSL2 Ubuntu.

**Implemented system.** A standalone C++ FP32 CPU backend provides naive multiplication, configurable cache blocking, compiler SIMD and OpenMP. The FP16 Triton GPU backend provides tiled GEMM and fused linear+bias+ReLU. A unified CLI supports hardware detection, shapes, search strategies, correctness and timing. A two-layer GPU MLP evaluates eager, compiled, custom and graph execution. The offline dashboard distinguishes saved measurements from synthetic examples; live computation occurs through the CLI.

**Evaluation.** The repeated GPU study tests sixteen unseen shapes with twelve configurations; CPU uses eight training and six held-out shapes with sixteen custom configurations. Both use three process trials. Predictive and random searches each evaluate three candidates. Independent sweeps score frozen choices. FP64/PyTorch references check numerical behavior. Compilation/preparation, search wall time, execution and model wall latency are reported separately. Historical measurements are hash-protected.

**Main findings.** GPU RF top-3 achieves 1.060× versus fixed C04, but its 95% shape-bootstrap interval, .984–1.135, includes parity. CPU heuristic top-3 achieves 2.101× versus fixed single-thread B64T1; median tuning is 176 ms versus 1,094 ms exhaustive. Paired predictive-versus-random intervals include parity on both targets. The best single-thread CPU blocking/SIMD configuration is descriptively 13.30× faster than naive multiplication, but optimized PyTorch wins every measured CPU shape.

**Inference finding.** KernelLab device intervals can be shorter while model wall latency is worse. Graph replay reduces repeated launch overhead. A final matched-graph test gives PyTorch/KernelLab medians of 36.09/35.86 us at batch 32 and 38.48/39.45 us at batch 128, with mixed trial ordering. It does not establish a consistent custom advantage.

**Contribution and limits.** The contribution is the working implementation and transparent evaluation, not invention of tiling, SIMD, forests or graph execution. One laptop, small datasets, three trials, uncontrolled host conditions and resident inputs limit generalization. CPU RF is deferred. FP32 CPU and FP16 GPU results are separate; no direct architectural speed ratio is claimed. CPU neural-network inference, energy and another-machine portability are unverified.

**Verification and delivery.** Seventeen Python tests, standalone native checks and offline dashboard checks pass. Deliverables include the detailed report, raw/derived CSV and JSON evidence, PNG/PDF figures, presentation/demo material and a manifest of hardware, software, flags, seeds, commands and hashes. Start with [FINAL_REPORT.md](FINAL_REPORT.md), [FINAL_STATUS.md](FINAL_STATUS.md) and [README.md](README.md).
