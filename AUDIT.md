# Final technical audit

30 November 2026. Scope: existing CPU/GPU kernels, selectors, repeated experiments, inference paths, dashboard and evidence. Historical measurements were read, not regenerated. The only added measurement is the matched PyTorch/KernelLab CUDA Graph comparison.

| Audit area | Finding and disposition |
| --- | --- |
| CPU correctness | FP32 native outputs checked against FP64; odd tiles, rectangular shapes, overwrite and invalid/alias cases tested. All final study rows record success. No general numerical guarantee for arbitrary input distributions. |
| GPU correctness | FP16 kernels accumulate in FP32; modern tests check rounded FP64 and eager PyTorch, including partial/fused tiles. Historical quick CSV predates stronger reference metadata; it remains historical evidence, not the final repeated headline. |
| Whole-shape separation | GPU frozen forest has six training shapes; sixteen repeated test shapes are disjoint. CPU has eight training/six test shapes. Final tests reconstruct shortlists from training-only inputs and check stored model hashes. |
| Selection/scoring | Each modern policy measures its candidates; a subsequent full sweep scores frozen choices. Positive exhaustive regret is valid under noisy independent retiming. Earlier four-fold replay reused observations and is labeled exploratory. |
| Fair candidate budgets | Predictive and random both test three candidates; random has three seeds per trial. Fixed counts one validation. Exhaustive has 12 GPU/16 CPU candidates. Offline collection is additional cost. |
| Predictive benefit | Paired random/predictive ratios: CPU 0.982 [0.882,1.090], GPU 1.046 [0.979,1.118]. Neither excludes parity. No claim of superiority. |
| CPU threads | Final 1/2/4/8 counts fit eight exposed CPUs; PyTorch intra-op controlled, inter-op one; OpenMP dynamic disabled. Initial binding-limited pilot retained/excluded. Requested threads are recorded; per-call team occupancy was not instrumented. |
| CPU versus PyTorch | Same FP32 inputs/shapes, independent reference and matched thread options. Native timing excludes Python dispatch while PyTorch includes it. PyTorch wins all shapes despite this asymmetry. PyTorch build can use more advanced ISA paths. |
| GPU caching | All repeated policies start after common precompilation. First-use wall includes compilation/loading/execution; no compiler-only time. Fresh process disk directories do not eliminate OS/driver caches. |
| Inference warm/cold | Warm synchronized wall, enqueue and device intervals are separate. Existing cold costs are stage sums after CUDA initialization; batch/order cache effects prevent isolated cold-start claims. |
| Inference baseline gap | Existing graph result compared KernelLab replay with eager/default-compiled PyTorch. Added final_inference_check.py: both paths graphed, same inputs/weights/precision/protocol. Results are mixed; no stable custom advantage. |
| Device event interpretation | 32-operation graph intervals include gaps. Old replay-only event intervals use different amortization. Final matched graph uses identical event protocol for both, but host enqueue gaps can remain; primary conclusion uses wall medians. |
| Precision/transfer scope | CPU FP32 and GPU FP16 are separate. No direct cross-device ratio. Resident GPU inputs exclude host-device transfers. |
| Statistical unit | Bootstrap whole shapes after combining inner samples/trials; inference plots show process medians. Few shapes/trials and repeated random subsets limit inference. No precise population CI claimed. |
| Known disturbance | First final CPU trial briefly overlapped CLI smoke tests. Preserved and disclosed; no silent removal or fabricated replacement. |
| Interface labels | Browser controls display saved artifacts. Legacy “Live GEMM” heading clarified as saved hardware-tuning results. Synthetic mode remains isolated. |
| Reproducibility | Historical SHA-256 protection includes original CPU/GPU and later studies; manifest includes current source hashes, versions, compiler commands, seeds and commands. Fresh installation elsewhere remains unverified. |

Verification outputs: `final_results/python_tests.txt` (17 tests), `native_test.txt`, `pip_check.txt`, `dashboard_tests.txt`, plus actual matched-graph JSON trials. Numerical measurements are not modified to make tests pass. The final checks verify invariants and selected GPU/CPU correctness cases; they do not re-execute every historical benchmark configuration.

No CPU RF, additional ML model or new architecture was added. Remaining methodological limitations are documented rather than retroactively “fixed” in historical measurements.
