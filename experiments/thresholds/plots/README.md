# Measured STOP run plan and initial figures

[Figures 1–5](figures.pdf) · [Per-run plot data](metrics.csv) · [Per-machine constraint checks](../runs.csv)

The preview reuses 120 completed runs (seeds 17–19). The planned run follows
the original plotting notebook's 30 seeds, 0–29. Four scenarios × five fleet
sizes × two energy modes × 30 seeds gives 1,200 runs, or 360,000 one-second
rounds. Use the same seed across both modes and fleet sizes. Each additional
seed shuffles countries and rotates the hardware order, continuing the
rotation used at seed 17. Keep V=5, T=300, the measured profiles, GÉANT trace,
equal demand weighting and [thresholds](../scenarios.json) fixed.
The expanded run will include the first three seeds again.

From the project root, regenerate the preview with

```bash
python3 src/calibration/paper_plots.py results-thresholds experiments/thresholds/plots
```

With the same results-paper input and build-sweep/STOP binary, run the full
experiment in a fresh directory. Use one worker for isolated solver timings
or record the job count when running concurrently.

```bash
python3 src/calibration/thresholds.py results-paper results-thresholds-30 --notebook-seeds --jobs 24
python3 src/calibration/paper_plots.py results-thresholds-30 results-thresholds-30/plots
```

Compare the two scenarios files, verify the paired runs and review the
carbon_ok, delay_ok and performance_ok fields in runs.csv by mode. Inspect
final backlog in seconds alongside the mean queues before drawing stability
conclusions. Each box summarizes one value per seed. The center line is
the median. Three seeds give a preliminary picture of variability.

The plotting script adapts get_positions and plot_single from plots.ipynb
and the mean solver time from plots_et.ipynb. It keeps the original units,
panel order, logarithmic queue and response axes, and target lines. The two
series are gross and incremental STOP. There are no baseline algorithms in
the measured logs. For accuracy, idle rounds have no score, so we use the
assigned-demand weighted score instead of averaging the round scores.
Whisper uses per-clip word accuracy. Carbon, response and Q are averaged
over all machines and all rounds. A fleet mean below target can conceal
individual machine violations. Figure 5 measures STOP computation, excluding
inference and communication. Figure 6 requires deferral data absent here.

The [completed 30-seed study](../30-seeds/README.md) includes all 1,200 simulations and the full figures.
