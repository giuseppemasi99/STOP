# STOP acceptance-weight sweep

[Results and plots](sweep.pdf) · [All V values](summary.csv) · [By fleet size](fleet.csv) · [Run data](runs.csv)

Each tested V covers seeds 0–29 and three through seven machines, separately for gross and incremental energy. YOLO receives 10–1,000 arrivals per second and Whisper receives 10–100. The two workloads use the [frozen low-load thresholds](../../thresholds/scenarios.json), analytical dispatch, measured feedback and the same placements as the [V = 5 baseline](../30-seeds/). Each simulation runs for 300 one-second rounds.

## Choosing V

For fixed queues let P(x) include all assignment and machine activation penalties, and let N(x) count assigned demands. The solver minimizes P(x) − V N(x). Given N(b) > N(a), assignment b beats a exactly when

    V > (P(b) − P(a)) / (N(b) − N(a)).

The empty-machine shortcut bypasses this comparison. Later queue states depend on earlier assignments. Theorem IV.5 of the STOP paper gives a long-run objective gap bound of (B + C)/V under its assumptions. The bound requires constants and does not determine the best V for 300 rounds.

The [summary selection](summary-best.csv) uses one V per workload and energy mode. The [fleet selection](fleet-best.csv) allows a different V for each fleet size. The ranking first maximizes the count of runs satisfying all targets, then mean assigned demands per second. A row with all_pass=False is a diagnostic result. No tested choice passed every run in that group.

- Assigned demands per second equals the number admitted divided by 300. Work can remain queued at the end. Acceptance is the mean of per-run percentages.
- The response and carbon budgets apply to each machine's time average including idle rounds. Score weights each assigned demand equally. The maximum ratios and minimum score margin can occur in different runs.
- The sweep refines the grid around observed violations. All selections are in-sample, with no guarantee for unseen seeds or longer horizons.

## Reproduction

Use the prepared results-paper profiles and results-analytical-30 placements from the previous experiment. Run from the repository root with fresh output paths. The original jobs overlapped, so solver timings reflect concurrent CPU load.

```bash
cmake --build build-sweep -j4
python3 src/calibration/low_v.py results-low-v-main --jobs 60
python3 src/calibration/low_v.py results-low-v-audio --model Whisper --values 3000 3500 4000 4500 5000 10000 20000 50000 100000 --jobs 24
python3 src/calibration/low_v.py results-low-v-image --model Yolo --values 0.001 0.01 0.2 0.25 0.5 --jobs 32
python3 src/calibration/low_v.py results-low-v-fine-y --model Yolo --values 0.3 0.35 0.4 0.45 --jobs 32
python3 src/calibration/low_v.py results-low-v-fine-w --model Whisper --values 4600 4700 4800 4900 --jobs 12
python3 src/calibration/low_v_report.py experiments/analytical/low-v results-low-v-{main,audio,image,fine-y,fine-w}
```

The report checks every grid point against baseline arrival counts and thresholds, verifies placements and compares all V = 5 run metrics except solver time. The fallbacks column counts failed LP relaxations solved by exact active-set enumeration. This preserves the same objective and constraints.
