Public copy: machine-specific home paths are normalized to `/home/<WSL_USER>`; replace the placeholder with your WSL user name. The original local log remains in the source workspace.

# KernelLab experiment log

## 2026-11-29 · Phase 1

### Repository and runtime

Read all nine files listed by `rg --files --hidden -g '!.git/**' -g '!.venv/**'` before editing. `git status --short --branch` reported that this directory has no Git metadata. The existing GPU benchmark offers four quick workloads and twelve configurations. Its `launch` function can also run one configuration directly. The folder initially contained no measurement CSVs.

| Command (PowerShell, from `D:\KernelLab`) | Observed result |
| --- | --- |
| `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv` | NVIDIA GeForce RTX 5060 Laptop GPU, driver 610.88, 8151 MiB |
| `wsl.exe --list --verbose` | Sandbox returned `Wsl/E_ACCESSDENIED`. With host access, Ubuntu was running as WSL version 2. |
| `wsl.exe -d Ubuntu -- bash -lc 'pwd; cat /etc/os-release; uname -r; command -v python3; python3 --version; nvidia-smi; ls -ld /dev/dxg /mnt/d/KernelLab; ls -a ~; python3 -m pip show torch triton'` | Project mounted at `/mnt/d/KernelLab`, Ubuntu 24.04.4 LTS, kernel 6.18.58.1-microsoft-standard-WSL2, Python 3.12.3. WSL saw the GPU and `/dev/dxg`. System Python reported both packages missing. |
| `wsl.exe -d Ubuntu -- bash -lc 'find ~/projects ~/.local -name pyvenv.cfg -print; df -h ~ /mnt/d/KernelLab; dpkg-query -W python3.12-venv; du -sh ~/.cache/pip'` | No venv found in the readable paths searched. One unrelated directory denied access. Ubuntu had 952 GiB available and the venv package installed. |
| `wsl.exe -d Ubuntu -- bash -lc 'command -v cc; command -v gcc; ls /usr/include/python3.12/Python.h; python3 -m py_compile real_benchmark.py analyze_results.py cpu_benchmark.py'` | Both compilers and the Python header were present. All three scripts passed the syntax check. |

### Isolated GPU environment

Commands issued inside WSL Ubuntu (via PowerShell's `wsl.exe -d Ubuntu -- bash -lc`).

```bash
python3 -m venv ~/.venvs/kernellab && ~/.venvs/kernellab/bin/python -m pip --version
~/.venvs/kernellab/bin/python -m pip install --progress-bar off torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

The first command reported pip 24.0 in the dedicated environment. The second exited with status 0 and installed torch 2.11.0+cu128 and its pinned Triton 3.6.0 dependency. The version pin follows the project's CUDA 12.8 setup and an official wheel listing. [PyTorch release installation commands](https://pytorch.org/get-started/previous-versions/)

### Implementation plan

1. Check PyTorch CUDA availability, launch the project's smallest tile configuration on one tile, synchronize, and compare every output element with PyTorch.
2. After the correctness checkpoint, persist configuration failures and collect the four-shape quick sweep.
3. Evaluate held-out shapes, checking candidate selection when a configuration fails and preserving the fixed C04 baseline. Produce the comparison CSV and plot.
4. Run the separate CPU FP32 threading experiment, verify the dashboard against the measured CSV and selector, and prepare the report and faculty demo.

Code review identified three items for those later stages. The GPU sweep prints exceptions to stderr but its CSV contains only successful configurations. The Python evaluator restricts candidate IDs to those with a successful held-out row before ranking, which can reveal test-shape availability when a kernel fails. The browser uses a five-neighbor analytical-cost residual predictor while the Python evaluator uses three neighbors and PyTorch-normalized latencies. Their top-3 choices can therefore differ on the same measurements.

### Reproduce the Phase 1 correctness check in Ubuntu

Use one complete C01 tile with seeded FP16 inputs. Filling the output with NaNs makes unwritten elements fail the comparison. This check has no timing loop.

```bash
cd /mnt/d/KernelLab
~/.venvs/kernellab/bin/python - <<'PY'
import torch
import triton
from real_benchmark import CONFIGS, launch

print(f"torch={torch.__version__} cuda_build={torch.version.cuda} triton={triton.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print(f"gpu={torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)}")
cfg = CONFIGS[0]
m, n, k = cfg.bm, cfg.bn, cfg.bk
torch.manual_seed(43)
a = torch.randn((m, k), device="cuda:0", dtype=torch.float16)
b = torch.randn((k, n), device="cuda:0", dtype=torch.float16)
out = torch.full((m, n), float("nan"), device=a.device, dtype=a.dtype)
ref = torch.mm(a, b)
launch(a, b, out, cfg)
torch.cuda.synchronize()
torch.testing.assert_close(out, ref, atol=0.001, rtol=0.001)
max_error = (out.float() - ref.float()).abs().max().item()
print(f"PASS {cfg.id} M={m} N={n} K={k} warps={cfg.warps} stages={cfg.stages} "
      f"elements={out.numel()} max_abs_error={max_error:.8g}")
PY
```

### Observed GPU result

Executed the Python block above through standard input to `wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -`. It exited with status 0.

```text
torch=2.11.0+cu128 cuda_build=12.8 triton=3.6.0
cuda_available=True
gpu=NVIDIA GeForce RTX 5060 Laptop GPU capability=(12, 0)
PASS C01 M=16 N=32 K=32 warps=4 stages=2 elements=512 max_abs_error=0
```

PyTorch emitted one import warning, `Failed to initialize NumPy: No module named 'numpy'`. The tensor-only calculation and assertion completed. Both outputs matched exactly for this seed, one shape and one configuration. Multi-tile execution, masked boundaries, additional reduction blocks, other configurations and latencies still require testing. No performance CSV was generated. The next experiment is the quick sweep with a durable failure log.

## 2026-11-29 · Phase 2 quick GPU benchmark

Reran the seeded C01 smoke check above via the WSL virtual environment. All 512 outputs matched PyTorch exactly. PyTorch again reported CUDA available on the NVIDIA GeForce RTX 5060 Laptop GPU, capability 12.0, with torch 2.11.0+cu128 and Triton 3.6.0. The Windows hardware query above returned driver 610.88 and 8151 MiB. The missing-NumPy warning recurred. Both GPU commands exited successfully.

Added a NaN fill before each configuration's correctness launch so that an unwritten output cannot inherit a passing value. The fill and elementwise assertion are outside the timed section. The benchmark compared FP16 outputs against `torch.mm` with seed 43, absolute tolerance 0.25 and relative tolerance 0.02. Each reported max absolute difference was zero.

Command run from PowerShell in the project directory:

```powershell
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- bash -o pipefail -c '/home/<WSL_USER>/.venvs/kernellab/bin/python -u real_benchmark.py --profile quick --warmup 30 --rep 70 --output measurements.csv 2>&1 | tee quick_benchmark.log'
```

Warmup and repetition arguments are time budgets in milliseconds. The run printed `Saved 48 valid measurements to /mnt/d/KernelLab/measurements.csv`. All 48 attempts passed. The [complete run log](quick_benchmark.log) includes both output streams.

| M × N × K | Fastest measured Triton configuration | Triton (µs) | PyTorch (µs) |
| --- | --- | ---: | ---: |
| 256 × 256 × 256 | C09 | 11.049634 | 11.414857 |
| 512 × 512 × 512 | C05 | 17.875126 | 20.410545 |
| 1024 × 1024 × 1024 | C09 | 73.805257 | 76.958627 |
| 512 × 2048 × 512 | C07 | 43.331556 | 42.881352 |

CSV verification via the WSL environment read back all 48 unique expected shape/configuration pairs, checked configuration parameters, device, FP16 precision, finite positive timings and finite nonnegative errors. Each shape had one consistent PyTorch baseline. The table gives the lowest Triton latency within each shape from this single sweep. Run-to-run variation and partial boundary tiles remain untested. Next step is held-out selector evaluation on these recorded measurements.

## 2026-11-29 · Phase 3 held-out evaluation

Revised the Python evaluator so only training records enter the ranking function. It logs incomplete held-out sweeps, preserves the requested fixed baseline, reports the fixed/shortlist/exhaustive counts and retains measured latency precision. The model's distance, weighting, neighbor count, shortlist size and fixed baseline followed the existing defaults. All four folds were evaluated.

Commands run from PowerShell:

```powershell
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -m pip show matplotlib numpy
wsl.exe -d Ubuntu -- /home/<WSL_USER>/.venvs/kernellab/bin/python -m pip install --progress-bar off matplotlib
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- env MPLBACKEND=Agg /home/<WSL_USER>/.venvs/kernellab/bin/python analyze_results.py --input measurements.csv --output comparison.csv --plot comparison.png
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -m unittest -v test_analyze_results
```

The package query found neither plotting dependency. Installation succeeded with Matplotlib 3.11.2 and NumPy 2.5.5. The evaluator used a temporary Matplotlib cache after the default cache path denied access. It wrote four CSV rows and a 1320 × 742 PNG. A separate read-back checked the fixed, shortlisted and exhaustive latencies and candidate counts against the 48 original records. The PNG passed file validation and visual inspection.

All three regression tests passed, covering held-out timing perturbation, missing fixed or shortlisted records, and separation by device and precision. The four folds gave a geometric-mean speedup of 1.1968× over C04 and a geometric-mean latency ratio of 1.0356× to exhaustive. Counts were 4 fixed, 12 shortlisted and 48 exhaustive across folds. No tuning-time measurement was taken. See [RESULTS.md](RESULTS.md) for per-shape results. The dashboard still has its own selector; aligning it with the evaluated model is a later demo task.

## 2026-11-29 · Phase 4 CPU reference and offline dashboard

WSL reported an AMD Ryzen 7 250 w/ Radeon 780M Graphics, with eight logical CPUs available to this process (affinity 0–7). PyTorch 2.11.0+cu128 ran the FP32 tensors on CPU. Seed 43 produced the same pair of inputs for every thread count within a shape. Each case checked the configured intra-op thread count and compared all output elements to a one-thread FP64 matrix product. The assertion used `rtol=1e-4` and `atol=5e-4`. Each latency is the median of seven timed calls after two warm-ups with a preallocated output.

```powershell
wsl.exe -d Ubuntu -- bash -lc 'lscpu; nproc; taskset -pc $$'
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -u cpu_benchmark.py --sizes 256,512,1024 --threads 1,2,4,8 --repeats 7 --output cpu_measurements.csv
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- bash -lc '~/.venvs/kernellab/bin/python -m py_compile cpu_benchmark.py bundle_dashboard.py && ~/.venvs/kernellab/bin/python bundle_dashboard.py && ~/.venvs/kernellab/bin/python -m unittest -v test_analyze_results'
node --check dashboard.js
```

All 12 CPU cases passed. Largest observed absolute error was 0.0000697024057. Each entry below is measured FP32 latency in µs. The 8-thread 512³ case was especially slow. This single sweep does not isolate the cause. [Raw CPU rows](cpu_measurements.csv)

| Shape | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 458.23 | 2774.67 | 305.01 | 412.08 |
| 512³ | 3198.11 | 1997.31 | 1802.30 | 15942.57 |
| 1024³ | 29797.70 | 18615.85 | 13181.15 | 23742.82 |

The dashboard defaults to the bundled GPU FP16 sweep, with separate CPU FP32 and synthetic views. The bundle is generated from the two measured CSVs. Local browser import accepts a new raw GPU benchmark, and the measured selector matches the Python protocol. Four-thread speedups in the CPU view use the one-thread CPU timing for the same shape as their baseline.

Headless Chrome opened `file:///D:/KernelLab/index.html` using an isolated profile. A Node harness (`node -` from PowerShell) initially evaluated the page before its scripts loaded. After waiting for dashboard initialization, the checks passed for all four folds and all three strategies with both bundled and file-imported data. Compared selected configuration, latency, speedup, ordered shortlist, row count and candidate effort with `comparison.csv`. Confirmed the bundled CPU records and all displayed table cells against the raw CPU CSV. Synthetic and CPU inputs were rejected by the GPU importer. Invalid custom dimensions hid stale results. All three views fit a 390 px page viewport. Python syntax checks, JavaScript syntax check and all three existing selector regression tests passed. Faculty demo steps and snapshot refresh commands are in the README. The short report and presentation remain for the submission stage.

## 2026-11-29 · Faculty demonstration verification

The report, six-slide outline and timed walkthrough use the saved quick GPU and CPU sweeps. Fresh measurements were written under `/tmp/kernellab-faculty.i7PHdISb` in WSL. Benchmark, selector and dashboard source code were unchanged during this stage. [Report](REPORT.md) · [Slides](PRESENTATION_OUTLINE.md) · [Demo script](DEMO_SCRIPT.md)

### Commands and observed outcomes

- From WSL in `/mnt/d/KernelLab`, activated `~/.venvs/kernellab`. The two installation commands in the README reported requirements already satisfied. `python -m pip check` found no broken requirements. CUDA reported torch 2.11.0+cu128, Triton 3.6.0, CUDA 12.8, capability (12, 0). The installed `do_bench` signature confirmed its default return mode is mean.
- `python -m unittest discover -v` discovered all three selector tests and passed them. `python -m py_compile *.py`, `node --check dashboard.js` and `node --check dashboard_data.js` all exited 0.
- Scratch creation used `mktemp -d /tmp/kernellab-faculty.XXXXXXXX`. Copied the four Python pipeline scripts into the scratch folder. With the venv active, ran the Bash commands below sequentially from that folder.

```bash
set -o pipefail
python -u real_benchmark.py --profile quick --warmup 30 --rep 70 --output measurements.csv 2>&1 | tee quick_benchmark.log
python -u cpu_benchmark.py --sizes 256,512,1024 --threads 1,2,4,8 --repeats 7 --output cpu_measurements.csv
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/kernellab-faculty.i7PHdISb/mpl python analyze_results.py --input measurements.csv --output comparison.csv --plot comparison.png
python bundle_dashboard.py
python -u real_benchmark.py --profile full --warmup 30 --rep 70 --output full_measurements.csv 2>&1 | tee full_benchmark.log
```

| Rehearsal check | Observed |
| --- | --- |
| GPU quick / full | Verified all 48 / 132 unique expected shape/configuration pairs. Both profiles had zero observed max absolute error against GPU PyTorch for all rows. No configuration skips. |
| C01 at M=16, N=32, K=32 | One tile, all 512 outputs matched exactly at seed 43. |
| CPU | All 12 FP32 comparisons passed against the FP64 reference. This time eight threads won at 512³ and 1024³. Four threads still won at 256³. |
| Fresh quick selector replay | Four folds. Top-3 matched all four exhaustive winners, geometric-mean 1.2195× vs C04, with counts 4 / 12 / 48. In particular C05 replaced C09 as the 256³ exhaustive winner. The report identifies the saved sweep and uses it for the headline. |
| Saved-input replay | From the project root, regenerated the CSV and figure into the scratch `snapshot` subdirectory and bundled copies of the saved CPU and GPU inputs there. Direct `cmp` calls on `comparison.csv`, `comparison.png` and `dashboard_data.js` all returned 0. An initial shell-variable comparison passed a directory to `cmp` due to quoting across PowerShell and Bash. Retried with explicit filenames. |
| Offline Chrome | Ran the Phase 4 Node browser checks on the project’s local HTML. All four workloads × three strategies agreed with the Python results for both bundled and imported measurements. All 12 CPU rows, source labels, invalid input handling and return from synthetic mode passed. |

### Additional boundary check and failure

For seed 43, generated contiguous CUDA FP16 arrays of sizes 65 × 71 and 71 × 97. All C01–C12 launches wrote to NaN-filled output buffers and synchronized. A supplementary comparison to `torch.mm` with `atol=rtol=0.001` initially stopped at C01. A diagnostic run checked all 12; each had 247 / 6305 elements outside this stricter tolerance. Each passed the existing sweep criterion (`atol=0.25`, `rtol=0.02`). The maximum absolute difference was 0.03125 against GPU FP16 PyTorch and 0.0000152587890625 against a CPU FP64 product rounded to FP16. For the same inputs, GPU FP16 PyTorch differed from that rounded reference by as much as 0.03125. The checks used the existing tolerances throughout.

**Unverified.** Fresh OS and driver provisioning on another machine, other GPU models, numerical behavior across arbitrary inputs, end-to-end tuning time, energy, formal run-to-run uncertainty, and the presenter’s actual speaking time. No discovered repository unit tests remain unrun. For the presentation, open the saved dashboard at 512³ and follow the [timed script](DEMO_SCRIPT.md).

## 2026-11-30 · Inference extension

Read the working rules, README, historical log, kernels, selector/tests, CPU sweep and dashboard sources. Baseline `python -m unittest discover -v` passed all three existing tests. WSL GPU query returned the RTX 5060 Laptop GPU, 8151 MiB, driver 610.88. The existing evaluator is offline replay; selecting and scoring from one set of timings can favor a noisy minimum. The new live experiment uses an independent scoring sweep. The saved faculty CSVs remain the evidence for the earlier study.

**Numerical audit.** Added B-stride addressing and a comparison against a PyTorch FP64 product rounded to FP16 in the original sweep (`rtol=1.1e-3`, `atol=2e-3`) alongside its existing PyTorch FP16 check. A WSL inline check used seed 43 on (65,97,71) and (256,256,256), for contiguous and transposed B, all C01–C12. All 48 cases passed both comparisons. A profiler probe using CPU and CUDA activities emitted `CUPTI_ERROR_INVALID_DEVICE` and returned no CUDA kernel events. CUDA events around unrolled graph execution are used for the device-only metric. This environment did not have scikit-learn installed; the forest uses the existing NumPy dependency.

**Stage 1.** From `/mnt/d/KernelLab` with `~/.venvs/kernellab` active ran `python -u inference_benchmark.py collect`, `python -u inference_benchmark.py train` and `python -m unittest discover -v`. Collected 144 successful seeded GPU measurements (six shapes × two layouts × twelve configurations). Six whole-shape validation folds gave MAE 7.160 µs and median absolute percentage error 24.18%. Five tests passed, including the held-shape timing perturbation across both layouts.

**Stage 2, first live run.** Ran `python -u inference_benchmark.py tune` on four new GEMM shapes. Each policy ran in its own process with a fresh Triton cache. A separate twelve-configuration sweep scored its frozen choice. Fixed, random-3, forest-3 and exhaustive checked 1, 3, 3 and 12 candidates per shape. In the first run the forest had 2.946 s median in-runtime tuning time and a 1.126× geometric-mean execution speedup over C04. This preliminary run preceded launch-to-exit instrumentation. The final run is identified below.

**Stage 3.** Ran `python -u inference_benchmark.py fusion`. All 36 checks (three shapes × twelve configurations) passed against eager PyTorch and an FP64 reference rounded to FP16. At 128 × 256 × 128 the fixed C04 device times were 2.661 µs fused and 5.757 µs unfused. PyTorch took 3.840 µs. The largest fused vs PyTorch error on 65 × 97 × 71 was 0.001953125.

**Stages 4 and 5.** Ran `python -u inference_benchmark.py mlp`. The initial forward prototype passed both batch sizes. After extracting the reusable `prepare_mlp` entry point, reran the same command. The saved final run checked a fresh input through each prepared callable without retuning. Both batches matched PyTorch exactly on the timed input; max error versus the layer-rounded high-precision reference was 0.00048828125. Median synchronized PyTorch / KernelLab forward latencies were 176.58 / 184.55 µs at batch 32 and 179.42 / 176.67 µs at batch 128. KernelLab device-sequence latencies were 6.86 and 4.97 µs. Preparation took 3.37 and 3.13 s. Batch 32 had favored KernelLab in the preliminary prototype run (166.78 / 136.96 µs), so the end-to-end ordering is session-sensitive.

**Regression checks.** Ran `python -m py_compile *.py`, `node --check dashboard.js` and `python -m unittest discover -v`. All seven tests passed on the final MLP path. The first full-profile regression launch had a cross-shell quoting failure that resolved its scratch output as `/full_check.csv`, which denied access. The explicit filename below succeeded and saved 132 valid rows with both numerical checks enabled.

```bash
python -u real_benchmark.py --profile full --output /tmp/kernellab-extension-full-verification-20261130.csv --warmup 30 --rep 70
```

**Stage 6.** Ran `python bundle_dashboard.py` and opened the local HTML in isolated headless Chrome. The measured inference view agreed with the data files for both MLP batches and all 16 live policy/shape comparisons. The three fusion rows, 390 px layout, legacy GPU CSV import, CPU FP32 rows and transitions to and from the synthetic demo passed the browser checks.

**Final instrumented run and stage 7.** Added the parent's worker launch-to-exit timer around each policy subprocess. The initial launch request was interrupted by an approval-service usage limit before execution. On resumption the normal WSL approval path succeeded. From `/mnt/d/KernelLab` ran `~/.venvs/kernellab/bin/python -u inference_benchmark.py tune`. All sixteen policy runs and four independent scoring sweeps completed. For fixed / random / forest / exhaustive, median in-runtime tuning took 1.83 / 2.38 / 2.15 / 4.54 s and median inclusive worker time was 5.97 / 6.60 / 6.44 / 8.69 s. The forest beat C04 on four shapes, matched the independent winner on two and achieved a 1.805× geometric-mean execution speedup over C04. The difference from the first run documents substantial timing variability. The saved [tuning artifact](inference_results/tuning.json) and [findings](INFERENCE.md) refer to this final run.

Ran `python -m py_compile *.py`, `python bundle_dashboard.py` and `python -m unittest discover -v` inside the WSL venv. All seven tests passed, including the inclusive timing check, stored forest predictions and recomputation of selections from trials. Executed the Python example in `INFERENCE.md` on the GPU; its fresh-input comparison passed. On Windows `node --check dashboard.js` passed. The offline Chrome read-back matched all sixteen rows including both wall-time columns, both MLP batches and the three fusion rows; the CPU, GPU and synthetic views also passed. SHA-256 checks confirmed that the original faculty GPU and CPU CSVs, comparison CSV and plot retained their recorded contents. Remaining evidence gaps include CUPTI per-kernel active durations, repeat-session uncertainty, other precisions and other hardware.

## 2026-11-30: repeated performance and inference overhead study

Inspected existing instructions, progress, code and data; preserved working kernels, forest and earlier measurement files. Added `robust_benchmark.py`, `analyze_robust.py`, `test_robust.py` and `ROBUST_PROTOCOL.md`. Sixteen new complete shapes are disjoint from training and earlier workloads. Three independent processes each correctness-check all twelve configurations; policy choices are scored in a separate retiming sweep. Random-3 uses three seeds per trial. Shared first-use timing, warm selection wall time, candidate/device timing and complete process time are separate fields. Completed raw JSON trials are skipped on rerun.

Exact executed commands from PowerShell (all using local WSL GPU access):

```powershell
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -u robust_benchmark.py gemm
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -u robust_benchmark.py inference
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- env MPLCONFIGDIR=/tmp/kernellab-robust-mpl /home/<WSL_USER>/.venvs/kernellab/bin/python analyze_robust.py
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- bash -ec 'source ~/.venvs/kernellab/bin/activate; python -m unittest discover -v; python -m py_compile *.py; python bundle_dashboard.py'
node test_dashboard.cjs
```

GEMM completed all three trials, 576 configuration/shape/trial correctness checks, without a failed configuration. Raw results identify the NVIDIA GeForce RTX 5060 Laptop GPU and hash the frozen model. All six inference batch/trial cases passed common reference checks and changed-input checks across five backends. The initial inference attempt failed when capturing graph replay inside another CUDA Graph. Replaced that unsupported nested capture with single-replay event timing and reran all inference trials successfully. This device metric has different amortization and is explicitly excluded from direct kernel-only comparison. CPU profiler initialization emitted CUPTI invalid-device warnings; CPU operator records were available, GPU activity attribution was not.

RF top-3 geometric speedup is 1.060x (95% shape-bootstrap interval 0.984–1.135), random-3 1.014x (0.977–1.044), exhaustive 1.098x (1.032–1.166). Median warm tuning walls are 47.70, 47.02 and 187.05 ms, with 3, 3 and 12 candidates. RF improvement is not established by this interval. Graph replay reduced warm synchronized inference in all three trials at both batches; ordinary KernelLab and preallocation remained inconsistent. Default torch.compile was slower end to end in every trial. RESULTS.md records variability, first-use costs, conditional break-even, numerical methodology and limitations.

Final validation: all nine unittest tests passed in 9.940 seconds, including actual GPU partial-tile/fusion checks and raw-trial validation. Python compilation passed. Generated and visually inspected both PNG plots; vector PDFs are also saved. Bundled actual summary into the offline dashboard. Headless Chrome passed measured data equality, four repeated policy rows, both images, previous inference/GPU/CPU views, CSV validation, synthetic labels and 390 px layout. An initial inline `node -e` check failed from PowerShell quoting; saving the same script as `test_dashboard.cjs` and running it succeeded. No measurements were changed to resolve either failure.

Remaining limitations: isolated per-backend cold-process measurements, compiler-only instrumentation and CUPTI active-kernel durations are unverified. Three trials, one model/GPU, fixed preparation order and uncontrolled power/driver caches limit inference. Protocol and report disclose these explicitly. All three requested phases are complete within these stated measurement limits. Stopped before CPU optimization or additional architectures.

## 2026-11-30: Phase 4 custom x86 CPU backend

Read project working rules, README, earlier protocol/results/log and relevant kernel, selector, benchmark, dashboard and test sources before editing. Existing GPU kernels and measurements are unchanged. Added a separate C++ backend and Python wrapper, CPU experiment/analyzer, unified CLI and native tests. No packages or services installed.

### 4A: hardware, compiler and correctness

`wsl.exe -d Ubuntu -- lscpu` identified AMD Ryzen 7 250 w/ Radeon 780M Graphics, 8 logical CPUs, guest topology 4 cores / 2 threads, AVX2, FMA and AVX512F. Windows `Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors` also reported 4/8. This is reported topology, not a claim about physical silicon hidden by virtualization. `wsl.exe -d Ubuntu -- g++ --version` reported GCC 13.3.0. An initial combined Bash/Python toolchain probe failed from nested quoting before execution; separate commands succeeded.

From WSL `/mnt/d/KernelLab`, activated `source ~/.venvs/kernellab/bin/activate` and ran:

```bash
python cpu_backend.py
python -m unittest test_cpu_native -v
```

Build uses `g++ -O3 -std=c++17 -march=x86-64-v3 -fopenmp -ffp-contract=fast`, plus `-shared -fPIC` for the library and `-DKERNELLAB_MAIN` for the executable. Full commands and compiler/PyTorch/hardware metadata are in cpu_build/build.json. The SIMD report confirms 32-byte vectors in the blocked accumulation loop. Standalone C++ FP64-reference self-test passed; both initial Python tests passed (0.354 s), including partial tiles, multiple shapes, 1/8 threads, NaN overwrite checks, invalid arguments and alias rejection.

### 4B–4C: local measurements and tuning

Ran `python -u cpu_experiment.py` through `wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -u cpu_experiment.py`.

The first pilot used OMP_PROC_BIND=close and OMP_PLACES=cores. A live check found the main-thread mask was {0,1}, causing the wrapper to offer only two threads despite OpenMP reporting eight processors. Stopped only identified pilot PIDs 22242 and 22212 with `wsl.exe -d Ubuntu -- kill 22242 22212`. Retained the completed pilot trial in cpu_results; it is excluded from final analysis. Changed final process binding to false. The probe then reported max_threads=8 and affinity {0,1,2,3,4,5,6,7}. Reran into separate cpu_results_final; all three processes finished successfully in 66.39, 65.20 and 65.15 seconds.

Final study: 14 shapes (8 training, 6 held out), 3 trials, 16 blocked tile/thread configurations plus naive and 4 PyTorch thread baselines = 882 full-sweep rows. All correctness checks passed against FP64 with atol=5e-4, rtol=1e-4. Each measured row retains 7 batched samples, median/quartiles, GFLOPS, error and settings. In addition, 108 policy/shape/trial comparisons validate and time their own candidates before an independent full score sweep. Random-3 has three seeds per trial. Fixed uses B64T1; heuristic-3 uses only nearest declared training shapes. Eight training shapes were judged insufficient for a meaningful CPU RF claim, so the explicitly permitted heuristic baseline was retained. No test timing enters its ranking.

Measured heuristic / random / exhaustive geometric execution speedups vs fixed are 2.101 / 2.138 / 2.180. Median tuning walls are 176.19 / 188.91 / 1094.32 ms with 3 / 3 / 16 candidates. Heuristic interval is 1.680–2.640, bootstrapping whole test shapes. The heuristic does not establish superiority over random. All timings include candidate validation/profiling in tuning wall; compilation and offline collection are separate. PyTorch wins every shape versus the best descriptive custom configuration. Best single-thread blocking/SIMD is descriptively 13.30x over naive; tile-64 8-thread vs 1-thread is 1.96x. These do not isolate the effects of SIMD and cache blocking.

One brief unified CPU/GPU smoke run overlapped the first final trial. This known disturbance, scheduling/thermal noise and the high independent-retiming regret are disclosed in CPU_RESULTS.md. No measurements were deleted or adjusted. The whole study is a small local prototype, not a controlled isolated-machine performance claim.

### 4D–4E: integration and reporting

Commands executed in the existing WSL venv:

```bash
python kernellab.py --detect > cpu_results_final/detected_hardware.json
python kernellab.py --target cpu --shape 128 96 160 --threads 4
python kernellab.py --target nvidia --shape 33 67 49
python kernellab.py --target cpu --shape 192 192 192 --strategy predict > cpu_results_final/cli_predict.json
MPLCONFIGDIR=/tmp/kernellab-cpu-mpl python analyze_cpu.py
python -m unittest discover -v
python -m py_compile *.py
python bundle_dashboard.py
```

The fixed CPU/GPU and CPU prediction paths passed actual correctness checks. All 13 Python tests passed in 5.746 s, including GPU fusion, CPU kernels, disjoint training and SHA-256 preservation checks of every historical measurement artifact. Generated CPU measurements/comparison CSVs, three PNG/vector-PDF plot pairs, CPU_RESULTS.md and dashboard bundle. Visually inspected all three figures. Updated README and RESULTS.md with measured conclusions and separate-precision labels. The combined chart shows only within-architecture ratios, not CPU FP32 versus GPU FP16 speedups.

On Windows ran `node --check dashboard.js` and `node test_dashboard.cjs`. Both passed. Browser checks cover all 14 native CPU shapes, 21 configurations each, all saved held-out policy rows, three images, exact JSON data, previous CPU/GPU/inference views, invalid CSV import, synthetic isolation and 390 px layout. Runtime execution is available through kernellab.py; browser controls display saved data. CPU/GPU configurations remain separate.

Remaining limits: CPU RF deferred, no hand-tuned register microkernel/packing, no native Windows or other CPU validation, no CPU neural-network inference path, no energy measurements, no equivalent-precision cross-device speed test. Exact compiler and thread settings, first pilot failure, known overlap and statistical limits are documented. Future research should add independent training shapes and stronger isolation before claiming predictive superiority.

Final unified-strategy verification ran the following in the WSL venv. All five commands exited 0 and reported correct=true, with candidate counts 3/16/3/3/12 respectively. Together with the earlier fixed and CPU-predict checks this exercises every target/strategy combination. Output files are separate integration evidence, not inputs to the benchmark statistics.

```bash
python kernellab.py --target cpu --shape 33 67 49 --strategy random > cpu_results_final/cli_cpu_random.json
python kernellab.py --target cpu --shape 33 67 49 --strategy exhaustive > cpu_results_final/cli_cpu_exhaustive.json
python kernellab.py --target nvidia --shape 33 67 49 --strategy predict > cpu_results_final/cli_gpu_predict.json
python kernellab.py --target nvidia --shape 33 67 49 --strategy random > cpu_results_final/cli_gpu_random.json
python kernellab.py --target nvidia --shape 33 67 49 --strategy exhaustive > cpu_results_final/cli_gpu_exhaustive.json
```

## 2026-11-30: Phase 5 final research evaluation and completion

Audited instructions, complete project pipeline, source/tests, protocol, CPU/GPU reports and saved outputs. No CPU/GPU kernel implementation or historical experimental artifact was rewritten. Added final_evaluation.py to derive unified latency/GFLOPS and policy tables, paired prediction-versus-random comparisons and a hardware/software/source/evidence manifest. The final preservation snapshot covers all earlier experiment directories, including the retained CPU pilot; tests confirm unchanged SHA-256 contents.

### Audit findings and one additional benchmark

Whole-shape separation and independent retiming are intact. Final tests reconstruct CPU/GPU shortlists and verify the frozen GPU model hash. Timing boundaries differ across old quick sweeps, repeated device intervals, CPU native/Python measurements and inference; the report separates them. GPU shared first-use times are compilation/loading/execution proxies. CPU fixed tuning is a deliberately single-thread reference. Cold inference figures are conditional stage sums. Known CPU overlap and limited trial counts remain disclosed.

The paired random/predictive ratio is 0.982 [0.882,1.090] on CPU and 1.046 [0.979,1.118] on GPU (whole-shape bootstrap). Neither establishes predictive superiority. No new GEMM sweep was needed.

An important inference baseline was missing: graph-replayed KernelLab had been compared with eager/default-compiled PyTorch. Added final_inference_check.py and ran three separate processes with fresh Triton cache directories, matching FP16 networks/inputs, two batches, 101 interleaved synchronized graph replays and 21 event batches per backend. Both PyTorch and KernelLab use graphs; correctness and changed-input checks passed for all cases. Saved new data only under final_results/matched_graphs-0/1/2.json.

```powershell
wsl.exe -d Ubuntu --cd /mnt/d/KernelLab -- /home/<WSL_USER>/.venvs/kernellab/bin/python -u final_inference_check.py
```

Matched PyTorch/KernelLab medians were 36.09/35.86 us at batch 32 and 38.48/39.45 us at batch 128. Trial ordering changes. The final conclusion is that graph replay reduces launch overhead, not that custom graph inference reliably beats equivalently graphed PyTorch. The old measurements remain available and unmodified.

### Final artifacts and literature

Created FINAL_REPORT.md (all fourteen requested sections), AUDIT.md, FACULTY_PRESENTATION.md (nine slides), PRESENTATION_SCRIPT.md (planned 5–7 minutes), FACULTY_DEMO.md (planned two minutes), TECHNICAL_QA.md (15 answers), PROJECT_SUMMARY.md and FINAL_STATUS.md. The actual speaking time is unverified. Final derived kernel table has 1458 rows (882 CPU plus 576 GPU); policy table has 396 rows (108 CPU plus 288 GPU), with source paths and separate precision/timing labels.

Verified eight references using author/institutional papers, Springer, USENIX, JMLR, official Triton and PyTorch sources. ACM's DOI landing page for Goto/van de Geijn returned 403; accessible author manuscript and institutional publication listing verified it. No external performance result was used as a project measurement. Literature explains established techniques; project contribution is explicitly implementation/integration/evaluation rather than algorithmic invention.

### Verification and reproducibility

Executed in WSL, from /mnt/d/KernelLab with the existing venv:

```bash
source ~/.venvs/kernellab/bin/activate
export MPLCONFIGDIR=/tmp/kernellab-final-mpl
python final_evaluation.py > final_results/analysis_log.json
python final_evaluation.py --manifest
python bundle_dashboard.py
python -m unittest discover -v > final_results/python_tests.txt 2>&1
python -m py_compile *.py
./cpu_build/cpu_selftest > final_results/native_test.txt
python -m pip check > final_results/pip_check.txt
```

All 17 tests passed in 3.811 seconds, with no skipped cases. Native reference checks, Python syntax and package consistency passed. CUDA still reports RTX 5060, capability 12.0, 8151 MiB, driver 610.88. Current versions: Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0, NumPy 2.5.5 and Matplotlib 3.11.2. Manifest includes full package list, CPU compiler commands, seeds, flags, thread settings, hardware/guest memory, commands and hashes.

Polished existing dashboard with a saved-evidence notice, links to final deliverables, architecture-specific policy overview, separate wall-time/candidate measures, repeated GPU workload/strategy controls and matched-graph figure. Renamed the earlier “Live GEMM” heading to saved hardware-tuning results. Kept historical GPU, CPU, inference and synthetic features. `node --check dashboard.js` and `node test_dashboard.cjs` passed: all 14 CPU workloads/21 settings, all 16 repeated GPU workloads/four policy categories, independent latency/GFLOPS/count/wall values, all old views/import checks and 390 px layout. Final overview hides in synthetic mode. Browser output and screenshot are saved under final_results.

Completion is scoped to this local prototype. CPU RF, CPU model inference, isolated cold starts, GPU active-kernel attribution, equivalent-precision cross-device comparisons, energy and other-machine installation remain incomplete/unverified. No new architecture or ML model was added. The README and final status explain how to reproduce and how to avoid overwriting historical snapshots.

Final handoff checks: visually inspected the matched-graph plot and saved CPU dashboard screenshot. All 31 relative links in the eight final documents resolve. Presentation script is 905 words (planned 5–7 minutes); project summary is 409 words. Ran the exact short CPU/GPU demo commands, saving final_results/demo_cpu.json and demo_gpu.json; both reported correct=true. Refreshed the dashboard bundle and manifest after all final documents. A manifest invocation without MPLCONFIGDIR emitted a permission warning for the default Matplotlib cache, used a temporary fallback and completed successfully; README now exports a writable cache path and the final manifest refresh uses it explicitly. This did not affect any measurements.

```bash
python kernellab.py --target cpu --shape 33 67 49 --threads 1 > final_results/demo_cpu.json
python kernellab.py --target nvidia --shape 33 67 49 --gpu-config C04 > final_results/demo_gpu.json
MPLCONFIGDIR=/tmp/kernellab-final-mpl python final_evaluation.py --manifest
```

### Faculty demo preparation

Reviewed the existing dashboard, CLI, MLP worker, saved inference outputs, and presentation materials. Proposed a live MLP smoke run that writes only to `/tmp/kernellab-live-mlp.json` and uses the preserved `inference_results/forest.json`. Attempted `wsl.exe bash -lc 'source ~/.venvs/kernellab/bin/activate && cd /mnt/d/KernelLab && python inference_benchmark.py mlp-worker --case 0 --output inference_results --worker-result /tmp/kernellab-live-mlp.json ...'` from the current PowerShell tool session. WSL returned `Wsl/E_ACCESSDENIED` before Python or GPU execution; this demo path was not reverified in this session, and no new measurements were collected. Next action: run the exact MLP worker command from an interactive WSL terminal before the faculty presentation. The earlier recorded MLP and short CPU/GPU CLI checks remain the verified evidence.

Revised PRESENTATION_SCRIPT.md and FACULTY_DEMO.md to use team voice, explain the MLP's seeded weights, foreground the matched PyTorch graph baseline, and give a non-overwriting live MLP command with a saved-data fallback. Updated the presentation outline's transition accordingly. Checked the new documents for first-person singular language and prohibited individual/agent labels. No new performance results were added.

The user's subsequent interactive WSL transcript showed `python kernellab.py --detect` with CUDA available on the RTX 5060 and a successful `inference_benchmark.py mlp-worker --case 0` run. The user-provided output reported C01 for both layers, max error versus PyTorch 0.0, warm forward 161.36 us PyTorch versus 184.08 us KernelLab, and 2998.03 ms preparation. This is one user-run demo observation, not a new repeated research trial. It supersedes the earlier *interactive-run-needed* next action, although automated WSL access remains denied in this tool session.

Added `faculty_demo_terminal.py` as a compact, non-overwriting wrapper around the existing live MLP case. It prints summarized hardware, CPU topology, configuration details, correctness checks, warm forward times and preparation wall time. Updated FACULTY_DEMO.md and README.md with `python faculty_demo_terminal.py --batch 32`. Static checks completed with the workspace Python: `python -m py_compile faculty_demo_terminal.py`, `python faculty_demo_terminal.py --help`, and a formatter smoke call using the saved `inference_results/mlp.json` case. The saved-format output showed labeled sections and selected C02/C01 settings. The new wrapper's GPU execution was not run from this automated session because `wsl.exe` returns `Wsl/E_ACCESSDENIED`; next action is to run it in the interactive WSL terminal.
