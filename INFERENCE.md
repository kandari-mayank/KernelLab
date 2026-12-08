# KernelLab inference experiment

This extension runs locally on the RTX 5060 Laptop GPU. It uses the existing FP16 Triton GEMM, the project's PyTorch environment and NumPy. The measured inference view and the earlier four-shape faculty demo use separate datasets.

## Reproduce in WSL Ubuntu

From the repository root, use the virtual environment documented in the README. Training and inference run offline. The default output directory is `inference_results/`. For a separate run, supply the same `--output PATH` to each experiment stage. Running a stage again refreshes its outputs; after changing inputs or kernels, rerun the downstream stages before bundling.

```bash
cd /mnt/d/KernelLab
source ~/.venvs/kernellab/bin/activate
python -u inference_benchmark.py collect
python -u inference_benchmark.py train
python -u inference_benchmark.py tune
python -u inference_benchmark.py fusion
python -u inference_benchmark.py mlp
python bundle_dashboard.py
python -m unittest discover -v
```

Open `index.html` and choose **Measured inference**. The older GPU and CPU views retain their saved experiments. The dashboard needs no Python process or server.

## Results on the RTX 5060 Laptop GPU

**The device-time advantage did not consistently carry over to a complete forward.** These are the final recorded medians for the reusable prepared MLP. Speedup is PyTorch wall latency divided by KernelLab wall latency. Both batches matched eager PyTorch exactly on the measured input. The largest difference from the rounded high-precision network reference was 0.00048828125.

| Batch | Hidden / output config | PyTorch device (µs) | KernelLab device (µs) | PyTorch end-to-end (µs) | KernelLab end-to-end (µs) | End-to-end speedup | One-time preparation |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | C02 / C01 | 9.09 | 6.86 | 176.58 | 184.55 | 0.957× | 3.37 s |
| 128 | C01 / C05 | 6.91 | 4.97 | 179.42 | 176.67 | 1.016× | 3.13 s |

Batch 32 lost 7.98 µs per synchronized forward. Batch 128 saved 2.76 µs in this run, a small difference relative to its preparation cost. The data establish neither a stable end-to-end speedup nor a measured payback period. [Raw forward times and layer choices](inference_results/mlp.json)

The forest's six whole-shape validation folds had a mean absolute latency error of **7.16 µs** and a median absolute percentage error of **24.18%**. Fitting the final forest took **0.369 s**. On the four new shapes, the live policies produced the following independent execution scores. Ratios use equal weight per shape.

| Policy | Candidates per shape | Median tuning wall (s) | Median worker launch-to-exit (s) | Geometric-mean execution speedup over C04 | Median regret vs independent best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed C04 | 1 | 1.83 | 5.97 | 1.000× | 100.18% |
| Random | 3 | 2.38 | 6.60 | 1.519× | 27.28% |
| Forest | 3 | 2.15 | 6.44 | 1.805× | 0.31% |
| Exhaustive | 12 | 4.54 | 8.69 | 1.423× | 35.95% |

In the final instrumented run the forest beat fixed C04 on all four shapes and matched the fastest independently retimed kernel on two. Its largest miss was 128 × 64 × 256, where C01 took 29.81% longer than the independently fastest C05. The median tuning and worker times above measure the actual cost of checking each policy's candidates. [Live trials](inference_results/tuning.json)

The first run of the same four policy comparisons gave the forest a 1.126× geometric-mean speedup over C04 and 53.72% median regret. It lost to C04 on two shapes. The rerun added worker timing and recorded predictions with the same fitted forest. Independent remeasurement can change rankings, even for the winner of the exhaustive search. These observations provide limited evidence for a stable advantage over random or exhaustive tuning. [Run history](PROGRESS.md)

At 128 × 256 × 128, fixed C04 took **2.66 µs fused**, **5.76 µs unfused**, and PyTorch took **3.84 µs** in the device timing harness. All 36 fused shape/configuration checks passed. On the odd shape the largest difference from PyTorch FP16 was 0.001953125. [Fused results](inference_results/fusion.json)

## Reuse a tuned MLP

For a CUDA FP16 `Sequential(Linear with bias, ReLU, Linear without bias)`, prepare once per input shape, then call the result on new contiguous FP16 inputs of that shape. The returned layer records contain the predicted shortlist, three real candidate timings and the selected kernel. Keep the model on the same device with its parameter storage in place.

```python
import json
from pathlib import Path
import torch
from inference_benchmark import prepare_mlp

torch.manual_seed(43)
network = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 64, bias=False)).cuda().half().eval()
forest = json.loads(Path("inference_results/forest.json").read_text())
with torch.inference_mode():
    example = torch.randn(32, 128, device="cuda", dtype=torch.float16)
    forward, layers = prepare_mlp(network, example, forest)
    new_input = torch.randn_like(example)
    torch.testing.assert_close(forward(new_input), network(new_input), atol=0.002, rtol=0.0011)
```

## Measurement protocol

**Training.** Each training shape is measured with the twelve existing tile/warp/stage combinations on both contiguous B and a transposed, noncontiguous B view. Each view represents identical weights within that shape. Shape/layout task order and candidate order are seeded and shuffled. Features are log₂ M/N/K, FP16 indicator, B layout, block M/N/K, warps, stages, output tile count and reduction tile count. Only FP16 is implemented; the dtype feature is constant in this study.

The NumPy Random Forest bootstraps measurement rows for 40 regression trees, samples up to four varying features at each split and minimizes squared error in log latency. Maximum depth is nine and each split leaves at least two samples on both sides. Predictions exponentiate the mean leaf log latency. Every validation fold holds out an entire M/N/K triple across **both** layouts and all configurations. The deployable forest is then fitted on all six training shapes. The four shapes used for live testing are disjoint from all six. [Training rows](inference_results/training.csv) · [Out-of-fold predictions](inference_results/forest_validation.csv)

**Device timing.** Each device latency is the median of seven CUDA-event samples after warm-up. Each sample brackets one replay of 32 copies of the operation in a CUDA graph and is divided by 32. Inputs stay on the GPU. This measures warmed device execution, including device dispatch and gaps between kernels. Graph capture, Python dispatch for the 32 individual operations and tensor transfers are outside that interval. WSL's CUPTI profiler returned no kernel activity events, so a sum of individual kernel-active durations is unavailable.

**Live policy comparison.** For each unseen shape the four strategies actually launch, check and time their candidates on the GPU. Fixed uses C04. Random samples three distinct configurations using a recorded seed. The forest ranks all twelve and checks the predicted three. Exhaustive checks twelve. Strategy order varies by shape. Each strategy/shape gets its own process and fresh Triton compilation-cache directory. Wall time starts before choosing candidates and ends after picking the winner and synchronizing. It includes ranking, any Triton JIT misses, correctness checks, graph capture and timing. Process startup, loading the saved forest, CUDA context initialization, common input/reference preparation and offline training are excluded. Driver and OS caches may persist. Even fixed incurs one verification/measurement in this protocol.

The parent process also times each worker from immediately before launch until exit. This second, inclusive measurement adds Python and CUDA startup, model and input setup, result serialization and process shutdown. The temporary cache directory is created before the worker starts. Offline profiling, forest fitting and the independent scoring sweep are separate costs.

After all four choices are frozen, a separate process retimes every configuration in a different order. Every policy is scored using this common independent sweep. Regret is 100 × (selected latency / fastest independently scored latency − 1). A configuration selected by exhaustive tuning can therefore have positive regret. The separate scoring sweep adds twelve research measurements per shape outside every policy's candidate count and wall time. [Trials, choices, independent scores and wall times](inference_results/tuning.json)

**Fused operator.** The existing tiled GEMM optionally adds a per-output bias to its FP32 accumulator and applies ReLU before storing FP16. It accepts a transposed view of a PyTorch weight tensor. The fusion benchmark checks all twelve configurations and times fixed C04 with and without fusion against eager PyTorch linear + ReLU. The unfused Triton path rounds the GEMM result to FP16 before the separate bias and ReLU operations. The additional 65 × 97 × 71 case exercises partial tiles on all axes. [Fused operator results](inference_results/fusion.json)

**MLP.** The two implementations use the same seeded GPU input and the same parameter storage for a 128 → 256 → 64 network. The hidden layer has bias and ReLU. The output is linear without bias. KernelLab reads transposed weight views without prepacking. The pure-GEMM forest proposes three configurations per layer; all three are verified and timed on the actual layer operation, including the hidden fusion. Each backend allocates forward outputs normally in eager inference. Both results are checked against PyTorch and a high-precision reference that reproduces FP16 layer boundaries.

At each batch size, measure synchronized wall latency for 41 individual forwards per backend after eight warm-ups, interleaving backend order with a fixed seed. This includes eager framework dispatch, output allocation, GPU work and completion synchronization. End-to-end here starts with a resident input and ends with a ready device output. Device-only time is measured separately with the CUDA graph protocol. Optimization wall time covers loading the forest, proposing and verifying six candidates on the actual weights, selecting two configurations and synchronizing. Each batch starts with a fresh Triton cache. The recorded offline forest fitting time excludes data collection and cross-validation. [MLP and raw wall-time samples](inference_results/mlp.json)

## Limits

One GPU, six training shapes, four live GEMM test shapes, one random shortlist per shape, two MLP batch sizes and one recorded final session limit generalization. The GEMM forest transfers its rankings to the fused hidden layer; the actual fused candidates are timed before selection. Training does not establish prediction accuracy for other precisions, operators or GPU architectures. Warm graph timing and synchronized single-request timing answer different questions. GPU clock state, driver caches and WSL scheduling were uncontrolled. Independent sessions, representative model weights, host transfers, serving queues, energy and cuBLAS/tuned graph baselines beyond the documented PyTorch comparisons remain untested.
