# Fifteen likely faculty questions

1. **What is original about KernelLab?** The project implements and integrates architecture-specific kernels, a shared execution interface, numerical checks, measured search, independent scoring and an auditable dashboard. Blocking, SIMD, forests and CUDA Graphs are established techniques. No novel algorithm is claimed.

2. **Why write kernels if PyTorch is already optimized?** It makes configuration, overhead and experimental design observable. The CPU result demonstrates that beating naive code is different from beating a mature optimized library. That is a useful research outcome, not a hidden failure.

3. **What does architecture-aware mean here?** CPU and GPU have different implementation and configuration spaces selected explicitly by the user. Runtime detection reports hardware capabilities. The predictor is device-specific; it does not learn cross-device transfer or choose CPU versus GPU automatically.

4. **How is correctness checked?** CPU FP32 is compared with FP64 using atol 5e-4 and rtol 1e-4. Modern GPU checks compare with rounded FP64 using atol .002 and rtol .0011, plus eager PyTorch. Partial tiles, overwrite behavior, fused operations and changed inference inputs are tested. This is evidence for tested inputs, not a numerical proof for all possible tensors.

5. **How is data leakage prevented?** Complete matrix shapes, including all configurations and layouts, are excluded from GPU training folds and final tests. CPU ranking consumes only declared training shapes. Test measurements verify shortlisted candidates but never produce the shortlist. Tests reconstruct the saved choices.

6. **Why use independent retiming?** Selecting the smallest noisy measurement and reporting that same value creates optimistic selection bias. A later full sweep scores frozen decisions. Because timing varies, even exhaustive search can have positive regret against the later minimum.

7. **Does Random Forest outperform random search?** Not established here. The paired random/predictive ratio is 1.046 with interval .979–1.118 on GPU. CPU heuristic gives .982 with interval .882–1.090. Both include parity. These intervals are conditional on the selected shapes and one laptop.

8. **Why was CPU RF deferred?** Eight training shapes were considered insufficient for a meaningful trained-model claim in this scope. The permitted nearest-shape heuristic provides a reproducible baseline. CPU RF is explicitly incomplete; the GPU forest is implemented and evaluated.

9. **Does testing fewer candidates mean faster tuning?** Not necessarily. Candidate counts omit prediction, validation, timing, compilation and offline collection. The project measures selection wall time separately. Reported reductions are descriptive ratios of pooled medians, not total lifecycle savings or paired causal estimates.

10. **Why do custom CPU kernels lose to PyTorch?** The simple backend lacks packing and sophisticated register blocking, while PyTorch uses an optimized MKL-enabled build and may use wider ISA paths. These are plausible explanations supported by implementation inspection, not isolated experimentally measured contributions.

11. **Why can faster GPU kernels yield slower inference?** End-to-end execution also includes dispatch, allocations, launches and synchronization. Those costs dominate small workloads. Device intervals and wall measurements have different boundaries; subtracting them does not precisely identify each overhead component.

12. **Does CUDA Graph replay prove KernelLab is faster?** It improves the original pipeline relative to eager execution. But the final matched-graph comparison has mixed winners and near-equal medians. It demonstrates a useful runtime technique, not consistent superiority over graphed PyTorch.

13. **Can the CPU and GPU numbers be directly compared?** Not these datasets. CPU is FP32; GPU is FP16, with different layouts/workloads and instrumentation. GPU transfers are excluded. Combined plots normalize within each architecture, and the report makes no absolute CPU/GPU speed claim.

14. **How reliable are the statistics and cold-start numbers?** Three process trials and a whole-shape bootstrap expose variation but do not establish population-wide guarantees. Power, scheduling and caches remain uncontrolled. Existing cold values are conditional stage sums after CUDA initialization, not isolated process-cold benchmarks. A known CPU overlap is disclosed.

15. **How would someone reproduce or extend this project?** Use the verified WSL venv and README commands, build the native backend, run tests, and inspect the manifest's versions, flags, seeds and hashes. Use new output directories for new experiments. Further work should strengthen kernels, baselines and experimental isolation before adding architectures or claiming better prediction.
