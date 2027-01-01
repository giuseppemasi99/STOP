# STOP with recalibrated thresholds

[Figure](fleet.pdf) · [Thresholds](scenarios.json) · [Per-run results](runs.csv) · [Fleet means](summary.csv)

This paired run changes only the three thresholds from the [paper scenarios](../paper/README.md).
The 120 configurations matched after excluding the thresholds and resolving
the profile file paths. All 36,000 per-round arrival counts matched.

Use the same reference calculation as the [calibration](../calibration/README.md)
with the arrivals and model variants from the paper. Average gross joules and
burst service seconds per inference equally across three hosts and three
model sizes. Multiply mean arrivals per second divided by five by mean energy,
mean grid intensity and mean PUE, then divide by 3.6 million for gCO₂e/s.
Use this same arrival count per reference machine times mean service plus
transfer time, then add mean propagation delay for the batch response target.
Average the three RTX 3080 model scores for the performance target.
Both energy modes share thresholds. These are in-sample reference values.

| Workload | Gross acceptance | Incremental acceptance | Gross passes | Incremental passes |
|---|---:|---:|---:|---:|
| YOLO low | 68.09% | 74.83% | 11/15 | 15/15 |
| YOLO high | 33.13% | 32.88% | 15/15 | 15/15 |
| Whisper low | 35.97% | 37.64% | 11/15 | 15/15 |
| Whisper high | 6.04% | 6.04% | 15/15 | 15/15 |

The eight failures were gross carbon overruns, up to 5.70%. The three checks
measure time-average carbon and batch response per machine including idle
rounds, and score across assigned demands. For Whisper high, the 16.84 s
batch target reflects 101 arrivals per reference machine per second. The
mean maximum final backlog was 153.74 s in both modes. Acceptance measures
assignments, and these checks do not establish physical queue stability.

Reproduce after generating results-paper with the paper experiment commands.
The script reuses the original profiles and country placements.

```bash
python3 src/calibration/thresholds.py results-paper results-thresholds --jobs 24
python3 src/calibration/report.py results-thresholds experiments/thresholds --title 'STOP  /  Recalibrated thresholds'
cp results-thresholds/scenarios.json experiments/thresholds/
```
