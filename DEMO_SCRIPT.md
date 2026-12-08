# KernelLab | 90-second live demonstration

**Set up before speaking.** Open `D:\KernelLab\index.html` in Chrome from the project folder. Select **Measured GPU · FP16**, workload **512 × 512 × 512**, and **Learned shortlist + verify top 3**. Keep the strategy menu and the four summary cards visible. The walkthrough uses the bundled measurements offline. The timing below is a speaking guide.

| Time | On screen | Say |
| --- | --- | --- |
| 0–15 s | Point to the GPU name, M, N, K and the fixed C04 bar. | “This is a real matrix multiplication on our RTX 5060 laptop GPU. Both inputs are 512 by 512. We measured twelve kernel settings and checked each output against PyTorch. The fixed configuration takes 23.76 microseconds.” |
| 15–35 s | Point to the predicted order, C09 and the **3 / 12** card. | “I held this shape out. Measurements from the other three shapes ranked C09, C07 and C04 first. Looking up just those three timings picks C09 at 20.56 microseconds. That beats the fixed kernel. Now let’s see what the shortlist missed.” |
| 35–50 s | Switch to **Exhaustive search**. Point to C05 and **12 / 12**. | “Checking every configuration finds C05 at 17.88 microseconds. The shortlist missed it and took fifteen percent longer. Across all four shapes, this is the only time it missed the fastest measured kernel.” |
| 50–70 s | Choose **1024 × 1024 × 1024**. Switch back to **Learned shortlist + verify top 3**. | “Here C09 takes 73.81 microseconds and matches exhaustive search. Three candidates instead of twelve means seventy-five percent fewer trials in this replay. We collected the full sweep first. We did not measure elapsed tuning time.” |
| 70–90 s | Open **Measured CPU · FP32**. Point to the 1024³ rows for one and four threads. | “This is a separate CPU experiment. On the Ryzen, four threads took 13.18 milliseconds against 29.80 for one in this run. The CPU comparison uses FP32 throughout. The GPU conclusion is narrower: earlier shapes helped choose a faster kernel on this laptop.” |

**If asked about repeatability:** The verification run changed some winners. At 256³, C05 replaced C09 as the fastest measured GPU kernel. Both runs are identified in the [verification log](PROGRESS.md). If the browser is unavailable, use the [saved plot](comparison.png) for the GPU walkthrough and the [CPU CSV](cpu_measurements.csv) for the final example.
