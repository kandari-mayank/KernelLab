# Faculty presentation script

Planned speaking time: approximately six minutes, followed by a short live demonstration. Timings have not been verified by a spoken rehearsal. Use the existing nine-slide outline in FACULTY_PRESENTATION.md. The figures and numerical results below come from saved local experiments.

## Slide 1 — The research question

Good morning. We built KernelLab to answer two questions. First, can a kernel designed for a particular processor and matrix shape run efficiently without testing every possible setting? Second, does a faster kernel make an entire neural-network inference faster?

These questions matter because matrix multiplication appears throughout machine learning, but performance depends on details such as matrix dimensions, memory layout, thread count and GPU tile size. The cost of choosing a configuration also matters. A fast kernel is less useful if finding it takes too long.

## Slide 2 — What we built

KernelLab has a C++ CPU backend and a Triton GPU backend. The CPU backend uses cache blocking, SIMD vectorization and OpenMP threads. The GPU backend uses tiled FP16 matrix multiplication and a fused linear, bias and ReLU layer. A common command-line interface selects the target and strategy. An offline dashboard presents saved measurements and identifies simulated examples separately.

Our contribution is the working integration and the evaluation process. Tiling, SIMD, Random Forests and CUDA Graphs are established techniques; we do not claim to have invented them or replaced a mature numerical library.

## Slide 3 — How we tested it

Correctness comes before timing. We compared CPU outputs with a higher-precision PyTorch reference and GPU outputs with PyTorch and a rounded high-precision reference. We kept complete matrix shapes out of training: the GPU predictor trained on six shapes and was evaluated on sixteen new shapes; the CPU heuristic used eight training and six different test shapes.

Each search strategy timed its own candidates, then we measured its chosen kernel again in a separate scoring sweep. We repeated the studies in three processes and tried several random shortlists. We report candidate counts, actual tuning wall time, kernel execution, compilation or preparation, and complete inference time separately.

## Slide 4 — CPU results

Our blocked and vectorized CPU implementation was substantially faster than our simple reference. The best single-thread custom configurations gave a descriptive geometric speedup of 13.30 times over naive multiplication. At tile size 64, eight threads gave 1.96 times the speed of one thread.

The winner changed with the shape. Yet optimized PyTorch was faster than our best custom CPU setting on all fourteen measured workloads. This is an important boundary: we improved a basic implementation, but our backend lacks the engineering of a mature numerical library. We present the gain over naive code and the loss to PyTorch together.

## Slide 5 — Search quality and cost

On the CPU, our workload-aware heuristic tested three of sixteen configurations. It achieved 2.101 times the execution speed of the chosen fixed single-thread setting, with 176 milliseconds median tuning time versus 1,094 milliseconds for exhaustive search. On the GPU, Random Forest top-three tested three of twelve configurations and took 47.70 milliseconds of warm tuning, versus 187.05 milliseconds for exhaustive search.

These are measured reductions in warm selection time for the tested workloads. They do not include all offline training or shared first-use costs. We also compared prediction with random search using the same three-candidate budget. Neither CPU nor GPU results establish that prediction is better than random-three. The GPU predictor's interval against fixed also includes no improvement. Our conclusion is that a small search can reduce effort here; the value of prediction remains an open question.

## Slide 6 — A faster kernel is not always a faster model

We used a small two-layer FP16 network with dimensions 128, 256 and 64. Its weights and inputs were identical across the implementations. This network is an inference benchmark with seeded weights, not a trained classifier. The Random Forest is the trained model in this project; it predicts kernel latency.

At batch 32, KernelLab's measured GPU device interval was 4.54 microseconds versus 10.62 for eager PyTorch. However, its complete warm forward took about 184 microseconds versus 165 for eager PyTorch. Python dispatch, allocations, launches and synchronization consumed time outside the arithmetic. Measuring only the kernel would have led us to the wrong application-level conclusion.

## Slide 7 — A fairer inference comparison

CUDA Graph replay reduced repeated launch overhead. Our first comparison showed a large improvement over eager PyTorch. We then applied graph replay to PyTorch too. With both paths graphed, the median synchronized times were 36.09 microseconds for PyTorch and 35.86 for KernelLab at batch 32. At batch 128, they were 38.48 and 39.45. The faster path varied across trials, so we do not claim a consistent KernelLab advantage.

This result supports the research direction: optimization must account for the whole execution path and use a matched baseline. The graph benefit was real for this workload, but it was available to PyTorch as well.

## Slide 8 — Limits and reproducibility

The study uses one laptop, small training sets, three process trials and one small inference network. Power and host scheduling were not fully controlled. GPU inputs were already on the device, so transfer time is excluded. CPU FP32 and GPU FP16 are separate experiments; we do not present their latency ratio as a hardware speedup.

We preserved raw trials, CSV files and plots. The reproducibility manifest records the hardware, software, compiler flags and random seeds. The project passed seventeen Python tests plus native and offline dashboard checks in its final verification run.

## Slide 9 — Conclusion and transition

KernelLab demonstrates that configuration and workload matter, that limited search can save measured tuning time, and that kernel gains can disappear at model level. It also shows why strong baselines matter: our CPU kernels do not beat optimized PyTorch, prediction is not proven better than equal-budget random search, and matched graph inference has no consistent custom winner.

Our result is a reproducible framework that reveals both successes and limits. We will now show a saved result, trace it to its measurement, and run the small inference workload on the GPU.
