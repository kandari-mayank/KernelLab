# Faculty live demonstration workflow

The browser shows saved measurements; it does not execute kernels. The WSL terminal runs live computation. The small MLP uses seeded weights as an inference workload and has no trained classification task. The separately trained Random Forest predicts GPU kernel latency.

## Prepare before the presentation

1. Open `D:\KernelLab\index.html` in Chrome. Select the measured views, not the synthetic tab.
2. Open a WSL terminal in `/mnt/d/KernelLab` and activate `~/.venvs/kernellab`.
3. Confirm `python kernellab.py --detect` reports CUDA and the RTX 5060. Keep the terminal and dashboard visible.
4. Rehearse the terminal demo command below in the interactive WSL session. Startup, compilation or power state can change its duration. It uses the existing MLP path and leaves preserved experiment files untouched.

The MLP worker succeeded in the user-provided interactive WSL transcript, including CUDA detection and correctness checks. The new compact terminal formatter has been checked against saved output, but this automated PowerShell session cannot launch WSL (`Wsl/E_ACCESSDENIED`), so rehearse the new command interactively before presenting.

## Suggested two-minute sequence

| Time | Action | What to say |
| --- | --- | --- |
| 0:00–0:25 | Show the dashboard's saved CPU and GPU tuning overview. | “These are local measurements. CPU FP32 and GPU FP16 are separate experiments. Three candidates and elapsed tuning time are distinct measures.” |
| 0:25–0:50 | Select a measured held-out workload and compare predictive, random and exhaustive strategies. | “The shortlist reduces measured search effort; it has not been shown to beat equal-budget random search.” |
| 0:50–1:15 | Open measured inference and the matched CUDA Graph plot. | “A faster device interval did not guarantee a faster full forward. With graph replay on both sides, the result was close.” |
| 1:15–2:00 | Run the MLP worker in WSL and display its summary. | “This executes both implementations with the same weights and input, checks the outputs, reports the selected two kernels and times a batch of 32.” |

## Live MLP command in the WSL terminal

```bash
source ~/.venvs/kernellab/bin/activate
cd /mnt/d/KernelLab
python faculty_demo_terminal.py --batch 32
```

The demo calls the existing MLP case, which also checks a changed input and a rounded high-precision reference. It raises an error rather than reporting a result if correctness fails. The numbers printed during the demonstration are a new live check, not a replacement for the repeated study. They may differ from its medians.

If GPU startup takes too long, run the previously verified short kernel check instead:

```bash
python kernellab.py --target nvidia --shape 33 67 49 --gpu-config C04
```

If WSL is unavailable, show the saved `final_results/demo_gpu.json`, `inference_results/mlp.json` and `final_results/matched_graphs.png`. Identify them explicitly as previous runs. Do not describe saved dashboard numbers as live output.
