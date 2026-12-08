# KernelLab — 48-hour MVP implementation guide

**Goal:** Produce a small, **real measured** architecture-aware ML kernel optimization project for SAT.

## Be precise about the scope

- **Main implementation:** NVIDIA GPU FP16 matrix multiplication written in Triton. Tune tile dimensions, warp count and pipeline stages.
- **Second architecture:** CPU FP32 PyTorch matrix multiplication with different thread counts. This is a reference performance experiment, **not** a custom CPU kernel optimizer.
- **Selector:** A simple nearest-neighbor workload-aware model that ranks GPU configurations for an unseen matrix shape. It verifies the predicted top 3 against measurements. It is a baseline, not a novel algorithm.
- **Dashboard:** `index.html` opens on the measured GPU FP16 sweep. Separate views show the CPU FP32 thread experiment and synthetic GPU demo.
- **Evidence:** Real GPU CSV, CPU CSV, leave-one-workload-out results CSV, latency plot, short conclusions.
- **Not included:** ARM target, automatic CUDA code generation, production-quality compiler, complete neural-network optimization, energy measurements.

## Day 1 — 6 to 8 focused hours

1. **Up to 2h — GPU environment:** Install WSL2 Ubuntu if needed, verify `nvidia-smi`, create a Python virtual environment and install CUDA-enabled PyTorch and Triton. See below.
2. **2h — Understand and run actual kernel:** Read `real_benchmark.py`. It defines a Triton matrix multiplication and 12 parameter configurations. Run the quick test, first with PyTorch correctness checks, then timed measurements.
3. **2h — Benchmark dataset:** Run quick or full profile. Save `measurements.csv`; investigate invalid configurations rather than silently assuming they worked.
4. **1h — Demonstrate:** Open `index.html`, import measured CSV, select multiple shapes and compare strategies.

## Day 2 — 6 to 8 focused hours

1. **2h — Automated selection:** Run `analyze_results.py` on GPU data. Study top-3 ranking vs exhaustive search on held-out matrix dimensions.
2. **1h — CPU experiment:** Run `cpu_benchmark.py` and analyze thread count vs matrix size. Do not compare CPU FP32 and GPU FP16 latency as an apples-to-apples architectural benchmark.
3. **2h — Validate and plot:** Use `comparison.csv` and `comparison.png`. Report absolute latency, candidate evaluations, and cases where the heuristic fails. Time GPU compilation / offline profiling separately if you can; the script does not time these.
4. **1–2h — Submission:** Create a 5–7 slide presentation with motivation, methodology, architecture, selector, benchmark graph, limitations, and future work. Add a 1–2 page short report and a 90-second live demo.

## Installation: Windows 11 laptop with RTX 5060

**Recommended:** WSL2 Ubuntu, NOT an ordinary Ubuntu VM in VirtualBox. Follow NVIDIA's official CUDA on WSL instructions: https://docs.nvidia.com/cuda/wsl-user-guide/ and PyTorch installation selector: https://pytorch.org/get-started/locally/ .

In **Windows PowerShell** (if WSL is not already set up):

```powershell
wsl --status
wsl --install -d Ubuntu
wsl --update
```

A restart may be necessary. Use an up-to-date NVIDIA Windows driver. Do **not** install a Linux NVIDIA display driver inside WSL.

Open Ubuntu in WSL and confirm GPU visibility:

```bash
nvidia-smi
sudo apt update
sudo apt install -y python3-venv python3-pip
```

Copy this unzipped project directory into your WSL home, then in the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# A PyTorch CUDA 12.8 wheel is appropriate for RTX 50-series Blackwell GPUs;
# check the official PyTorch selector if this command changes.
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton matplotlib
python -c "import torch,triton; print('torch',torch.__version__,'triton',triton.__version__); print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
```

**If GPU access fails:** Diagnose WSL/driver/PyTorch before changing project code. The GPU must be visible to PyTorch and supported by its CUDA wheel. If you spend over 2 hours on environment setup, keep a CPU-only analysis/demo as a fallback, but do NOT present synthetic data or CPU-only results as measured GPU optimization results.

## Running the project

```bash
# DAY 1: Real GPU kernels (12 configurations × 4 workloads in quick profile)
python real_benchmark.py --profile quick --output measurements.csv --warmup 30 --rep 70

# DAY 2: Workload-aware model; compare a top-3 shortlist vs exhaustive and fixed
python analyze_results.py --input measurements.csv --output comparison.csv --plot comparison.png

# CPU baseline (separate experiment, FP32)
python cpu_benchmark.py --output cpu_measurements.csv
```

To improve data quality, run the full GPU profile when your quick profile succeeds:

```bash
python real_benchmark.py --profile full --output measurements.csv
python analyze_results.py --input measurements.csv --output comparison.csv --plot comparison.png
```

Run `python bundle_dashboard.py` after updating the CPU and GPU CSVs, then open `index.html` in the project folder. **Import measured GPU CSV** lets you inspect a new GPU run immediately.

## How the automatic selector works

1. For a **held-out** test matrix shape, take training measurements from **other** shapes only.
2. Use log2(M), log2(N), log2(K) to find nearest training shapes.
3. Rank configurations according to their latency relative to that training workload's PyTorch baseline.
4. Select the top 3 predicted configurations.
5. Use the held-out benchmark measurements to simulate verifying those 3 candidates; select the fastest of those 3.
6. Compare with the best possible configuration from the complete measured sweep and with the fixed reference configuration C04.

The metric `candidate_reduction_pct` is **number of online candidate evaluations avoided** compared with exhaustive tuning. It is NOT elapsed tuning-time savings, because actual compilation, offline measurements and model training time are excluded. The procedure deliberately avoids training on the held-out shape.

## Definition of done

- [x] CUDA works and recognizes the GPU in WSL.
- [x] Kernel output passes numerical correctness checks against PyTorch.
- [x] At least 3 different GPU workloads have 4+ valid tuned configurations each.
- [x] `measurements.csv` has real measurements, device name, and configurations.
- [x] `comparison.csv` shows fixed vs exhaustive vs predicted top-3 for held-out workloads.
- [x] `comparison.png` generated from real measurements.
- [x] CPU benchmark (optional if time is tight).
- [x] Dashboard imports GPU measurement CSV successfully.
- [x] [Research report](REPORT.md) documents methodology, measured results, limitations and next steps.

## What to say to faculty

> I built a small GPU kernel auto-tuning prototype for matrix multiplication. The system evaluates how GPU tiling and execution settings affect kernel performance. I also implemented a workload-aware configuration selector that predicts promising kernel settings for unseen matrix dimensions, and compared the selector with exhaustive tuning and a fixed baseline. I measured CPU matrix multiplication separately for architectural context. This is a working research prototype; expanding to multiple low-level hardware backends, fused operators and stronger predictive models is future work.

## References

- NVIDIA CUDA on WSL: https://docs.nvidia.com/cuda/wsl-user-guide/
- PyTorch setup: https://pytorch.org/get-started/locally/
- Triton matrix multiplication: https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
