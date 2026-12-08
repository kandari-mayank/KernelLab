# KernelLab | Architecture-aware ML kernel optimization

## Final faculty evaluation package
**Public snapshot:** machine-specific home paths in the progress log, benchmark warning log and manifest are normalized. Internal working files and the separate faculty Word attachment are omitted. The numerical measurement files are copied unchanged.


Start with [FINAL_REPORT.md](FINAL_REPORT.md) and [FINAL_STATUS.md](FINAL_STATUS.md). The [audit](AUDIT.md) distinguishes verified behavior from limitations. The final matched-graph experiment finds no consistent KernelLab advantage over graphed PyTorch, and paired analysis does not establish prediction beating random-3 on CPU or GPU.

Presentation materials: [nine-slide outline](FACULTY_PRESENTATION.md), [5–7 minute script](PRESENTATION_SCRIPT.md), [two-minute live workflow](FACULTY_DEMO.md), [15 technical questions](TECHNICAL_QA.md), [one-page summary](PROJECT_SUMMARY.md). Older faculty/demo documents below remain historical snapshots.

The existing WSL Ubuntu environment and native library are verified locally. Recheck and regenerate **only final derived evidence** with:

```bash
cd /mnt/d/KernelLab
source ~/.venvs/kernellab/bin/activate
export MPLCONFIGDIR=/tmp/kernellab-final-mpl
python -m pip check
./cpu_build/cpu_selftest
python -m unittest discover -v
python -m py_compile *.py
python final_evaluation.py
python bundle_dashboard.py
python final_evaluation.py --manifest
```

There are 17 Python tests. From Windows PowerShell in `D:\KernelLab`, run `node --check dashboard.js` and `node test_dashboard.cjs` with installed Node/Chrome. Open `index.html`: CPU/GPU controls show saved measured trials, the inference view includes the matched-graph check, and the synthetic tab remains explicitly simulated. The browser does not execute kernels.

The [manifest](final_results/reproducibility.json) records detected hardware, full package versions, compiler flags, seeds, benchmark commands, current source/document hashes and historical artifact hashes. Final CSVs provide [kernel latency/GFLOPS](final_results/kernel_execution.csv) and [real policy trials](final_results/policy_trials.csv). `final_evaluation.py` verifies preservation before and after deriving results. Do not regenerate historical snapshots merely to refresh the final report.

For actual execution use `python kernellab.py --target cpu --shape 33 67 49 --threads 1` or `python kernellab.py --target nvidia --shape 33 67 49`. Build the CPU library using `python cpu_backend.py` if absent. Rebuilding updates build metadata; historical trials retain their original compiler metadata. Supported experimental execution is WSL/Linux, not native Windows Python.

For a compact, live GPU inference demonstration in WSL, run `python faculty_demo_terminal.py --batch 32`. It prints concise hardware information, both selected layer configurations, correctness checks, warm PyTorch/KernelLab latency and preparation time. It reuses the existing MLP code and does not overwrite historical results. The terminal output is one live run; use the repeated study for research claims.

Only the final fairness gap required new measurements: `python -u final_inference_check.py` collected three matched-graph trials in `final_results`. Existing files are skipped. For a fresh repetition preserve that snapshot and run in an isolated project copy, or explicitly extend the output handling; do not remove saved trials to force a rerun. The earlier benchmark scripts can overwrite output paths, so use new directories as shown in the manifest and protocol. The repeated GPU runner intentionally keeps the existing frozen forest.

Initial setup commands below document this machine's earlier installation. A clean installation on another machine, an offline wheel-cache bootstrap and native Windows compilation are **not** verified. No new dependencies were needed for the final evaluation; literature verification used the web, while all kernel experiments ran locally.

## Earlier project stages and commands

**Custom CPU backend (Phase 4).** Standalone C++ FP32 GEMM now supports cache tiles, AVX2/FMA vectorization and OpenMP. Three local trials cover 14 shapes and 1/2/4/8 threads. The CPU top-3 heuristic improves over single-thread fixed tuning, but does not establish an advantage over random-3; PyTorch CPU remains faster on all 14 shapes. [CPU methods and results](CPU_RESULTS.md). Choose **Measured CPU · FP32** for native configuration tables and held-out policy results; the earlier PyTorch-only table remains below.

Verified commands in WSL Ubuntu, from `/mnt/d/KernelLab`:

```bash
source ~/.venvs/kernellab/bin/activate
python cpu_backend.py                 # GCC build, vectorization report, standalone self-test
python -m unittest test_cpu_native -v
python kernellab.py --detect
python kernellab.py --target cpu --shape 128 96 160 --threads 4
python kernellab.py --target nvidia --shape 33 67 49
python -u cpu_experiment.py           # final output: cpu_results_final; existing trials skipped
MPLCONFIGDIR=/tmp/kernellab-cpu-mpl python analyze_cpu.py
python kernellab.py --target cpu --shape 192 192 192 --strategy predict
python -m unittest discover -v
python -m py_compile *.py
python bundle_dashboard.py
```

From PowerShell, `node test_dashboard.cjs` checks the offline dashboard in installed Chrome. Keep `cpu_results_final` and `robust_results` beside the HTML for plot images. The browser displays saved measurements; use the CLI for actual kernel execution.

The unified CLI supports `--strategy fixed|exhaustive|random|predict`, workload `--shape M N K`, and hardware detection. CPU fixed settings use `--tile` and `--threads`; GPU fixed settings use `--gpu-config C04`. Prediction means the CPU nearest-training-shape heuristic or the existing GPU RF, respectively. CPU uses FP32; GPU uses FP16. Transfers are excluded and no CPU/GPU speed ratio is claimed. CPU FP32 validation uses atol=5e-4, rtol=1e-4 against FP64.

GCC 13.3 and OpenMP were already available; no packages or services were installed. Exact build commands are in `cpu_build/build.json`, including `-O3 -std=c++17 -march=x86-64-v3 -fopenmp -ffp-contract=fast`. Rebuild on the destination host; the binary requires x86-64-v3. Only this AMD CPU under WSL was tested. CPU raw trials store hardware/compiler/thread settings and timing samples. A new collection can use `python cpu_experiment.py --output NEW_DIRECTORY`; the current analyzer intentionally reads the final snapshot directory. The earlier affinity-limited pilot in `cpu_results` is excluded. All 13 Python tests pass, including preservation hashes for historical measurements.

**Repeated GPU study (2026-11-30).** Sixteen new held-out shapes, three independent process trials, random-3 with multiple seeds, and eager/compiled/KernelLab/CUDA Graph inference are now measured. RF top-3's 1.060x execution speedup has a 95% workload-bootstrap interval of 0.984–1.135x, so an overall improvement is not established. Graph replay improved warm inference in all six batch/trial cases. See [current results and limitations](RESULTS.md) and [reproduction protocol](ROBUST_PROTOCOL.md). The earlier demo below describes the original snapshot, not this repeated study.

Run in the existing WSL environment:

```bash
source ~/.venvs/kernellab/bin/activate
cd /mnt/d/KernelLab
python -u robust_benchmark.py gemm
python -u robust_benchmark.py inference
MPLCONFIGDIR=/tmp/kernellab-robust-mpl python analyze_robust.py
python -m unittest discover -v
python -m py_compile *.py
python bundle_dashboard.py
```

Completed raw trials in `robust_results` are preserved and skipped. The analysis regenerates derived CSV, JSON, PNG and PDF files. Open **Measured inference** in the offline dashboard for the repeated-study plots and policy table. Keep the `robust_results` directory beside the dashboard for images. Test discovery now includes nine tests.

**Measured inference.** The offline dashboard now includes a two-layer FP16 MLP, a fused Triton linear + bias + ReLU kernel, and live Random Forest top-3 tuning against fixed, random-3 and exhaustive search. Select **Measured inference** to see synchronized forward latency, device-only latency, tuning wall time and where each policy won or lost. The new experiment uses the existing WSL virtual environment and NumPy. [Reproducible commands and technical findings](INFERENCE.md)

**Faculty demo:** Open `D:\KernelLab\index.html` in Chrome. It starts on the local RTX 5060 FP16 measurements and works offline. Keep `index.html`, `dashboard.js` and `dashboard_data.js` together. The CPU FP32 experiment and synthetic demo have their own views.

[90-second demo script](DEMO_SCRIPT.md) · [Six-slide outline](PRESENTATION_OUTLINE.md) · [Research report](REPORT.md)

## What to show

1. Select **512 × 512 × 512**. Fixed C04 takes 23.76 µs. The predicted top-3 selects C09 at 20.56 µs. Exhaustive search finds C05 at 17.88 µs.
2. Select **1024 × 1024 × 1024**. Both searches choose C09 at 73.81 µs, with 3 and 12 candidate evaluations in replay.
3. Select **Measured CPU · FP32**. At 1024³, the recorded medians were 29.80 ms for one thread and 13.18 ms for four. Each CPU speedup uses its own shape’s one-thread baseline.

The saved GPU sweep contains 48 configurations-by-shape measurements. The top-3 selector recovered the exhaustive winner on three of four held-out shapes, with a geometric-mean execution speedup of 1.1968× over fixed C04. Across the folds it used 12 candidate evaluations versus 48 for exhaustive. Elapsed tuning time was unmeasured. [GPU data](measurements.csv) · [Comparison CSV](comparison.csv) · [Latency plot](comparison.png) · [CPU data](cpu_measurements.csv)

## Verified local setup

The experiments ran under Windows 11 and WSL2 Ubuntu 24.04.4 with Python 3.12.3, the NVIDIA Windows driver 610.88 and the WSL GPU interface. The RTX 5060 Laptop GPU reported 8151 MiB and compute capability 12.0. The AMD Ryzen 7 250 exposed eight logical CPUs to WSL. On this machine the Python environment is already installed.

From **Windows PowerShell**, check the distro and enter Ubuntu:

```powershell
wsl.exe --list --verbose
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab
```

For an initial installation on this WSL setup, run the following in **Ubuntu Bash**. The original installation used the CUDA 12.8 PyTorch wheel, which installed Triton 3.6.0 as its dependency. Matplotlib 3.11.2 is the version used for the saved plot. The machine already had Python venv support and a C compiler. GPU access came from the Windows NVIDIA driver. [Local installation record](PROGRESS.md) · [PyTorch wheel listing](https://pytorch.org/get-started/previous-versions/)

```bash
cd /mnt/d/KernelLab
python3 -m venv ~/.venvs/kernellab
source ~/.venvs/kernellab/bin/activate
python -m pip install --progress-bar off torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --progress-bar off matplotlib==3.11.2
```

On subsequent visits, activate the existing environment and check the hardware before running kernels:

```bash
cd /mnt/d/KernelLab
source ~/.venvs/kernellab/bin/activate
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -m pip check
python -c "import torch,triton; print(torch.__version__,triton.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"
python -m unittest discover -v
```

The demo machine reports `2.11.0+cu128 3.6.0 12.8`, the RTX 5060 and capability `(12, 0)`. Test discovery includes the three original selector tests and four inference tests. The one-tile C01 smoke command and its observed result are in the [progress log](PROGRESS.md#reproduce-the-phase-1-correctness-check-in-ubuntu).

## Reproduce the evaluation or collect fresh timings

To **regenerate the comparison from the saved GPU measurements**, run the following in the activated environment. The output goes into a new temporary directory. The PNG uses Matplotlib’s headless backend and a writable cache.

```bash
cd /mnt/d/KernelLab
run_dir=$(mktemp -d /tmp/kernellab-faculty.XXXXXXXX)
export MPLBACKEND=Agg MPLCONFIGDIR="$run_dir/mpl"
python analyze_results.py --input measurements.csv --output "$run_dir/comparison.csv" --plot "$run_dir/comparison.png"
cmp comparison.csv "$run_dir/comparison.csv"
```

To **exercise the complete pipeline**, continue in the same shell. Copy the scripts and dashboard into the temporary directory so the faculty snapshot stays available. The GPU script writes successful measurements to CSV and prints failed configurations to the captured log. The GPU warm-up and repetition arguments are millisecond budgets.

```bash
cp real_benchmark.py cpu_benchmark.py analyze_results.py bundle_dashboard.py index.html dashboard.js "$run_dir/"
cd "$run_dir"
set -o pipefail
python -u real_benchmark.py --profile quick --warmup 30 --rep 70 --output measurements.csv 2>&1 | tee quick_benchmark.log
python -u cpu_benchmark.py --sizes 256,512,1024 --threads 1,2,4,8 --repeats 7 --output cpu_measurements.csv
python analyze_results.py --input measurements.csv --output comparison.csv --plot comparison.png
python bundle_dashboard.py
pwd
```

The quick run should yield 48 GPU rows, 12 CPU rows and four held-out comparisons. Check the run log for skips. Open the regenerated folder’s `index.html` to view that run, or use **Import measured GPU CSV** in the original dashboard to inspect a new GPU sweep. The optional full profile exercises 11 shapes and writes to its own file:

```bash
python -u real_benchmark.py --profile full --warmup 30 --rep 70 --output full_measurements.csv 2>&1 | tee full_benchmark.log
```

## Verification and limits

- All three discovered unit tests passed. They cover held-out timing independence, missing candidates and separation by device and precision. The rehearsal also passed the one-tile check, 48 quick GPU checks, 132 full-profile GPU checks and 12 CPU checks.
- Reanalyzing the saved inputs reproduced the comparison CSV, PNG and dashboard bundle byte-for-byte. Offline Chrome checks matched all four GPU workloads and all three strategies to the saved CSVs and verified the CPU table and synthetic labels.
- A fresh run changed some winners. The saved CPU and GPU studies have different precisions, kernels and timing methods. The evidence supports within-experiment comparisons on this laptop.
- The original faculty experiment uses warmed execution, resident tensors and offline replay. Its odd-shape trial met the benchmark tolerance and failed a tighter PyTorch FP16 check. The later inference experiment adds a rounded-FP64 check, live tuning and measured end-to-end forwards. Energy, confidence intervals, portability to a second GPU, clean installation on another computer and the presenter’s actual speaking time remain unverified. [Original methods](REPORT.md) · [Inference study](INFERENCE.md) · [Verification log](PROGRESS.md)
