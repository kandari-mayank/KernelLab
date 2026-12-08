# KernelLab final status

30 November 2026 · completion of the defined local research-prototype scope

## Implemented

- NVIDIA FP16 Triton GEMM and fused linear+bias+ReLU; configurable tiles, warps and stages.
- CPU FP32 C++ naive/blocked kernels with SIMD and OpenMP; runtime hardware detection and safe Python wrapper.
- GPU Random Forest top-3 and CPU nearest-shape heuristic; fixed, random-3 and exhaustive measured baselines.
- Whole-shape evaluation, repeated trials, independent scoring and explicit timing boundaries.
- GPU MLP eager/compiled/custom/preallocated/graph experiments and a final matched PyTorch/KernelLab graph check.
- Unified CLI, offline dashboard, preserved evidence, report, presentation materials and reproducibility manifest.

## Actually verified

- Local CUDA access: RTX 5060 Laptop GPU, 8151 MiB, capability 12.0; CPU Ryzen 7 250, eight exposed logical CPUs, AVX2/FMA/AVX512F.
- All **17 Python tests** passed in the final run, including real CPU/GPU correctness cases, selector/data invariants and historical preservation. [Test log](final_results/python_tests.txt).
- Standalone C++ FP64-reference self-test, Python compilation, package consistency and JavaScript syntax checks passed. [Native log](final_results/native_test.txt), [package check](final_results/pip_check.txt).
- Offline Chrome validates CPU/GPU configuration and policy displays, new final overview and repeated GPU controls, plots, CSV handling, precision/source labels and narrow layout. [Browser log](final_results/dashboard_tests.txt).
- Historical experiments remain unchanged by SHA-256 comparison. Existing raw results were audited; not every historical benchmark was rerun during final verification.
- The only new Phase 5 benchmark is three matched-graph trials, with both backends correct on original and changed inputs at batches 32/128.
- Eight external references checked using primary/official sources. ACM's GEMM landing page returned 403; accessible author/institutional copies verified that reference.

## Main numerical findings

| Finding | Observed result |
| --- | --- |
| GPU RF vs C04 | 1.060×; 95% shape interval .984–1.135; improvement not established |
| CPU heuristic vs B64T1 | 2.101×; 95% interval 1.680–2.640; deliberately single-thread baseline |
| Prediction vs random-3 | Neither paired interval excludes parity |
| CPU selection wall | Heuristic 176.19 ms / 3 candidates; exhaustive 1094.32 ms / 16 candidates |
| GPU warm selection wall | RF 47.70 ms / 3 candidates; exhaustive 187.05 ms / 12 candidates; shared first-use compilation excluded |
| CPU vs optimized PyTorch | PyTorch wins all fourteen shapes |
| Matched graph batch 32 | PyTorch 36.09 us; KernelLab 35.86 us; mixed trial ordering |
| Matched graph batch 128 | PyTorch 38.48 us; KernelLab 39.45 us; mixed trial ordering |

No direct CPU FP32/GPU FP16 speed ratio is reported. Candidate reduction is not total elapsed tuning-time reduction. The near-equal graph results are not claimed as a reliable performance improvement.

## Incomplete or outside the verified scope

CPU RF and CPU model inference; packed/register-tuned CPU microkernels; full active-kernel profiling; isolated process-cold backend comparisons; equivalent-precision cross-device/transfer-inclusive studies; controlled power/thermal experiments; energy; additional hardware; clean installation on another machine; an actually timed faculty speaking rehearsal. The 5–7 minute script and two-minute workflow are planned durations.

One laptop, small training/test sets, three trials, repeated random subsets and uncontrolled scheduling limit the statistics. A brief smoke-test overlap in the first final CPU trial is preserved and disclosed. The older isolated-kernel, warm-graph and inference timing protocols differ and are not pooled. Current source hashes cannot reconstruct missing historical source snapshots.

## Reproduce and inspect

In WSL, activate `~/.venvs/kernellab` and work in `/mnt/d/KernelLab`. Run `python -m unittest discover -v`, `./cpu_build/cpu_selftest`, `python final_evaluation.py`, and `python bundle_dashboard.py`. From Windows run `node test_dashboard.cjs`. The README documents the existing environment, build, execution and safe fresh-output commands.

Read [FINAL_REPORT.md](FINAL_REPORT.md) for methods and references, [AUDIT.md](AUDIT.md) for findings, and [final_results/reproducibility.json](final_results/reproducibility.json) for hardware, software, seeds, commands and hashes. [FACULTY_PRESENTATION.md](FACULTY_PRESENTATION.md), [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md), [FACULTY_DEMO.md](FACULTY_DEMO.md), [TECHNICAL_QA.md](TECHNICAL_QA.md) and [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) form the presentation package.
