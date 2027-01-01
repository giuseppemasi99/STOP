# STOP main experiment

The 120 runs use V=5, 300 one-second rounds, K=3 through 7, seeds 17–19,
equal weight per served demand, and the original [budgets and arrival ranges](../calibration/scenarios.json).
Hardware replicas, GÉANT sites and placement follow the [calibration setup](../calibration/README.md).
The same seeds and datasets were used for calibration. This repeat checks
reproducibility and does not provide independent validation.

![Fleet results](fleet.png)

Each row below averages 15 runs equally. The carbon check requires every
machine to meet its mean budget. All 120 runs passed both the served-score
and mean batch response checks.

| Workload | Gross acceptance | Incremental acceptance | Gross carbon passes | Incremental carbon passes |
|---|---:|---:|---:|---:|
| YOLO low | 68.88% | 75.58% | 15/15 | 15/15 |
| YOLO high | 60.14% | 65.56% | 11/15 | 15/15 |
| Whisper low | 46.65% | 51.64% | 6/15 | 15/15 |
| Whisper high | 36.27% | 39.33% | 8/15 | 15/15 |

[Runs](runs.csv) contains individual metrics and terminal queues.
[Summary](summary.csv) averages each group of three seeds and counts passing
runs. Acceptance counts assignments even when work remains at termination.
Score is in percent with a percentage-point margin. Delay and carbon percentages
use the largest machine average divided by the corresponding target. Each machine
average includes idle rounds. Final Z and W are fleet maxima, Y is global.
Incremental accounting subtracts idle energy and uses the same gross-derived
budgets. Its higher acceptance does not demonstrate lower total electricity use.

To reproduce, build STOP as described in the calibration notes and use a
fresh results directory. Plotting requires matplotlib.

```bash
python3 src/calibration/sweep.py --output results-main --values 5 --modes gross incremental --performance-weighting served --jobs 24
python3 src/calibration/report.py results-main experiments/main
```
