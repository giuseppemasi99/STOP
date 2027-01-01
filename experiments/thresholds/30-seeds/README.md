# STOP with measured inference across 30 seeds

[Shareable report](STOP-results.pdf) · [Figures 1–5](figures.pdf) · [Fleet-size summary](summary.csv) · [Individual runs](runs.csv) · [Plot data](metrics.csv) · [Queue and timing checks](queue-windows.csv)

**All 1,200 runs met the performance and mean response targets.** Carbon was the only constraint that failed. All 600 incremental runs passed all three checks, compared with 470 of 600 gross runs (78.33%). The two modes use the same carbon budgets but count different amounts of energy.

## Acceptance and constraint checks

Each row covers 150 runs per energy mode, combining five fleet sizes and 30 seeds. Acceptance is the mean of the per-run percentages of incoming demands that STOP assigned. A pass requires the score target and both budgets on every machine over 300 rounds.

| Scenario | Gross accepted | Incremental accepted | Gross passes | Incremental passes |
|---|---:|---:|---:|---:|
| YOLO low | 66.22% | 75.07% | 99/150 | 150/150 |
| Whisper low | 35.72% | 38.22% | 84/150 | 150/150 |
| YOLO high | 32.97% | 33.08% | 137/150 | 150/150 |
| Whisper high | 6.04% | 6.04% | 150/150 | 150/150 |
| Overall | 35.23% | 38.10% | 470/600 | 600/600 |

## What changes with load?

Incremental accounting raised mean acceptance most for YOLO low, by 8.85 percentage points. For both high-load scenarios, the difference was less than 0.12 percentage points. Incremental accounting subtracts idle energy, so higher acceptance alone does not demonstrate lower electricity use.

Larger fleets accepted more demands. Under gross accounting, mean YOLO low acceptance rose from 43.25% with three machines to 86.80% with seven. Whisper high rose from 3.71% to 8.28% over the same range.

| Scenario | Gross assigned/s | Incremental assigned/s | Gross score | Incremental score |
|---|---:|---:|---:|---:|
| YOLO low | 335.41 | 380.25 | 79.07% | 79.11% |
| Whisper low | 19.69 | 21.07 | 95.99% | 95.94% |
| YOLO high | 497.55 | 499.24 | 78.46% | 78.46% |
| Whisper high | 30.57 | 30.59 | 95.45% | 95.45% |

Whisper high admitted more queries per second than Whisper low despite its smaller acceptance fraction. Some accepted work remained queued at the end of the simulation.

## Experimental setup

We ran STOP for 300 one-second rounds with V = 5, three to seven machines and seeds 0–29. Four workloads, five fleet sizes, two energy modes and 30 seeds yielded 360,000 simulated rounds. The two energy modes shared the same arrivals, bandwidth and hardware placements for each paired run.

We profiled YOLO Nano, Medium and Large on 6,505 classification images and Whisper Tiny.en, Base.en and Small.en on 2,703 LibriSpeech clips. Simulated machines replicated measured RTX 2060, RTX 3070 Laptop and RTX 3080 hosts. We used time-compressed GÉANT traffic, modeled route delays and country-specific carbon intensities.

At each round we drew an arrival count uniformly from the inclusive ranges below and sampled inputs with replacement. STOP scheduled them using estimated costs and scores. We then replayed measured outcomes to update the processing backlog and the carbon, response and performance queues.

## How we set the thresholds

We retained the paper’s arrival limits and model sizes. Compared with the three-seed paper setup, we recalibrated the three thresholds and expanded to 30 seeds. Low and high refer to arrival limits. They do not guarantee that the fleet can handle the offered load.

| Scenario | Arrivals/s | Mean/s | Carbon (gCO₂e/s) | Response (s) | Score |
|---|---:|---:|---:|---:|---:|
| YOLO low | 10–1,000 | 505 | 0.00755 | 1.184 | 78.19% |
| Whisper low | 10–100 | 55 | 0.01409 | 1.839 | 94.82% |
| YOLO high | 10–3,000 | 1,505 | 0.02250 | 3.520 | 78.19% |
| Whisper high | 10–1,000 | 505 | 0.12937 | 16.844 | 94.82% |

**Carbon.** Divide mean arrivals by five reference machines. Multiply this count by mean gross joules per inference, mean carbon intensity in gCO₂e/kWh and mean power usage effectiveness. Divide by 3.6 million to convert joules to kWh. We measured GPU and CPU package energy with NVML and RAPL.

**Response.** Multiply the same per-machine count by mean service plus transfer time, then add mean one-way propagation. The reference batch starts with no backlog. We weighted the three hosts and three model sizes equally for energy and service time.

**Performance.** Average the three model-size scores on the RTX 3080 reference dataset. YOLO uses classification accuracy. Whisper averages the per-clip percentage 100 × max(0, 1 − word error rate). We used the same datasets for calibration and evaluation, so these results are in-sample.

## How to read Figures 1–5

Each box summarizes 30 runs at one fleet size. The center line is the median. Pink represents gross energy and blue represents incremental energy. Dotted lines mark the recalibrated targets. The tables report means, which can differ from the box medians.

Figures 1–4 show acceptance, mean computational backlog in GOp, mean emissions, mean batch response and accuracy. The queue and response axes use logarithmic scales. Accuracy weights each assigned demand equally. Carbon and response include idle rounds and average across machines.

**The fleet average hides all 130 carbon violations.** In each of these runs, at least one machine exceeded its budget while the fleet mean remained below it. Among failures, the median excess for the worst machine was 2.51% and the maximum was 9.37%. Whisper low accounted for 66 failures, YOLO low for 51 and YOLO high for 13.

## Remaining work in the queues

For Whisper high, STOP made identical assignments in 145 of 150 gross and incremental pairs. The fleet-average batch response was about 1.37 s in both modes. The table shows another aspect of service quality, the seconds of queued work on the busiest machine.

| Whisper high | Rounds 1–100 | 101–200 | 201–300 | At round 300 |
|---|---:|---:|---:|---:|
| Gross | 175.79 s | 141.03 s | 152.57 s | 149.39 s |
| Incremental | 175.95 s | 141.23 s | 152.33 s | 150.58 s |

For each round we converted each machine’s backlog to seconds using its measured processing rate, then took the largest value. The first three columns average that maximum over each window and all runs. The last column averages the final snapshot. Passing the three checks over 300 rounds cannot establish long-term queue stability.

## Solver timing

Figure 5 covers YOLO and Whisper with a maximum of 1,000 arrivals per round. Mean solver times were 5.3 ms and 7.2 ms respectively. Across all four workloads, six calls exceeded one second. All six occurred in YOLO high, outside Figure 5. The longest took 1.528 s.

We ran 24 simulation workers concurrently. Host load affects wall-clock timings. Simulation rounds remained one second regardless of solver time. The figures compare two STOP energy modes and do not include the paper’s other algorithms.

## Data and reproduction

The [run plan and commands](../plots/README.md) generate the raw results and figures. The [thresholds](scenarios.json) match the three-seed preview. All 120 overlapping runs matched the original simulation CSV except for solver time. The preview is included in the 1,200 runs.

Use [runs.csv](runs.csv) for worst-machine checks and [metrics.csv](metrics.csv) for fleet averages. In [queue-windows.csv](queue-windows.csv), `end_s` is the maximum final backlog, `identical_assignments` compares the input, machine and model across paired runs, and `over_1s` counts solver calls above one second.

Regenerate the fleet summary from the repository root with

```bash
python3 src/calibration/summarize.py results-thresholds-30/runs.csv --out results-thresholds-30/summary.csv
```
