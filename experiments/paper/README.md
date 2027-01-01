# STOP with the workload limits and thresholds of Figures 1–4

[Figure (PDF)](fleet.pdf) · [Per-run results](runs.csv) · [Three-seed means](summary.csv) · [Settings](scenarios.json)

| Figure | Workload | Inclusive arrivals/s | Carbon per machine (gCO₂e/s) | Batch response (s) | Score |
|---|---|---:|---:|---:|---:|
| 1 | YOLO low | 10–1,000 | 0.001 | 2 | 90% |
| 2 | Whisper low | 10–100 | 0.004 | 0.2 | 94% |
| 3 | YOLO high | 10–3,000 | 0.003 | 7 | 90% |
| 4 | Whisper high | 10–1,000 | 0.025 | 2 | 94% |

The paper's figure captions supply the upper limits and all three thresholds.
The lower limit of 10, uniform sampling with replacement, V=5, seeds 17–19,
equal weighting of assigned demands and both energy modes follow the previous
[measured experiment](../main/README.md). Each run covers 300 one-second
rounds. Each workload uses 3–7 machines. Low and high refer to arrival limits,
without a guarantee of feasibility. The hardware, measured model scores,
GÉANT network and solver implementation follow the [calibration](../calibration/README.md).
This is a STOP-only comparison on measured profiles. It does not reproduce
the paper's synthetic hardware, nominal accuracies or baseline algorithms.

The YOLO model order is Nano, Medium, Large. WhisperPaper uses Tiny.en, Base.en,
Small.en in that order. The derived profiles join Base by demand ID on each
GPU and verify the audio hash, size, duration and transcript. The original
Whisper and Whisper3 modes retain their prior definitions. Across the 60
Whisper runs, STOP assigned 103,258 demands to Base.

Each row below averages 15 runs equally. The last column counts runs meeting
the score target and both worst-machine mean budgets, including idle rounds.

| Scenario | Energy | Acceptance | Assigned/s | Score | All checks |
|---|---|---:|---:|---:|---:|
| YOLO low | Gross | 19.77% | 101.23 | 79.77% | 0/15 |
| YOLO low | Incremental | 40.52% | 207.34 | 79.85% | 0/15 |
| YOLO high | Gross | 16.78% | 256.12 | 79.73% | 0/15 |
| YOLO high | Incremental | 24.42% | 372.63 | 79.72% | 0/15 |
| Whisper low | Gross | 8.04% | 4.48 | 96.22% | 0/15 |
| Whisper low | Incremental | 8.11% | 4.52 | 96.26% | 0/15 |
| Whisper high | Gross | 7.03% | 36.01 | 94.84% | 13/15 |
| Whisper high | Incremental | 7.24% | 37.10 | 94.81% | 15/15 |

All YOLO runs missed 90%. The highest measured reference mean was 79.77%.
Whisper met 94% throughout. All Whisper low runs exceeded 0.2 s. Whisper high
has a tenfold looser response budget. Its mean maximum final backlog was
138.5 s gross and 122.3 s incremental. Assignment rates count work admitted
even if still queued at the end. Passing the three checks cannot establish
long-term physical queue stability. Plot scales vary by panel.

## Reproduce

From the repository root with the collected profiles present and STOP built
in build-sweep, choose a fresh raw output directory.

```bash
python3 src/calibration/sweep.py --paper --output results-paper --values 5 --modes gross incremental --performance-weighting served --jobs 24
python3 src/calibration/report.py results-paper experiments/paper
cp results-paper/scenarios.json experiments/paper/
```
