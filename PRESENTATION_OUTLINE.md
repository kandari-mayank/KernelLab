# KernelLab faculty presentation

## 1. Can three GPU trials find a good matrix-multiplication kernel?

- Show the four matrix shapes in the saved quick sweep. The same RTX 5060 ran every shape, but three configurations won across them.
- Frame the decision a runtime would face: keep one fixed kernel, evaluate all twelve options, or shortlist three using earlier workloads.

## 2. What changes between kernels?

- Sketch one tile of C = A × B. C04 computes a 64 × 64 output tile and advances 32 elements along K at a time. Its launch uses four warps and two pipeline stages.
- Show the 12 choices in the dashboard configuration table. All use FP16 inputs/outputs and FP32 accumulation. Each of the 48 saved outputs matched the PyTorch reference elementwise. [Configuration definitions](real_benchmark.py) · [GPU measurements](measurements.csv)

## 3. How a shape stays held out

- Use 512³ as the example. Hide its 12 timings. Rank the kernels from the other three shapes using log-dimension distance and latency relative to each neighbor’s PyTorch baseline.
- Reveal the predicted order **C09, C07, C04** before showing the held-out timings. The replay now has three choices. The exhaustive reference can inspect all twelve. [Fold results](comparison.csv)

## 4. Where the shortlist worked and where it missed

- Show the grouped latency plot. At 1024³, both searches chose C09 at 73.81 µs. At 512³, C09 took 20.56 µs and the exhaustive winner C05 took 17.88 µs.
- The shortlist matched the winner on three shapes. Across all four, its geometric-mean speedup over fixed C04 was 1.1968×. Its geometric-mean latency relative to exhaustive was 1.0356×. [Latency plot](comparison.png) · [GPU results](RESULTS.md)

## 5. Execution latency and search effort answer different questions

- Put **1 / 3 / 12** beside fixed, shortlist and exhaustive. Fixed evaluates its preset with no search. Across four folds, the two search strategies used 12 and 48 candidate evaluations in replay.
- Explain the cost of the evidence: all 48 original measurements had to be collected. Candidate count fell 75%. End-to-end tuning time, including compilation, was never timed.

## 6. What can we claim on this laptop?

- Switch to the CPU FP32 table. At 1024³, four threads gave a 2.26× speedup over one thread in the saved run. Eight threads won on a fresh rehearsal. Keep the comparison within the CPU experiment. [CPU measurements](cpu_measurements.csv)
- Close on the boundary of the result: a shortlist was promising on four shapes on one GPU. The next test is to freeze the model, retime its choices independently and measure the whole tuning process on new shapes. [Research report](REPORT.md)
