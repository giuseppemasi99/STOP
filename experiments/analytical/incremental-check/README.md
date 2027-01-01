# Incremental STOP with fixed weights

[Combined boxplots](combined.pdf) · [Full figures](figures.pdf) · [Paired results](paired.csv) · [Machine extrema](worst-machine.csv)

YOLO uses V = 0.31 and at most 1,000 arrivals per round. Whisper uses V = 5,300
and at most 100. Both use a minimum of 10, seeds 0–29 and 300 one-second
rounds. The same seeds were used for selection and evaluation.

Each box summarizes 30 runs. Acceptance is fleet-wide. The worst machine
is selected separately for each metric in each run, using the highest
300-round mean for queue, carbon and response and the lowest score among
machines that received assignments. The score constraint applies to the
fleet. The machine index in the CSV is zero-based.

## Reproduction

Run from the repository root with the dependencies in the top-level README,
including pandas and matplotlib. Use fresh output directories. Raw results
are ignored by Git. Skip commands for existing complete directories from
the same checkout. The first two runs prepare the joined profiles and
seed placements. Only the incremental rows of the fixed-weight reference
runs enter this comparison.

```bash
cmake -S . -B build-sweep -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$HOME/vcpkg/scripts/buildsystems/vcpkg.cmake"
cmake --build build-sweep -j4
python3 src/calibration/sweep.py --paper --output results-paper --values 5 --modes gross incremental --performance-weighting served --jobs 24
python3 src/calibration/low_v.py results-low-v-main --jobs 60
python3 src/calibration/low_v.py results-fixed-yolo --model Yolo --values 0.25 --jobs 24
python3 src/calibration/low_v.py results-fixed-whisper --model Whisper --values 4900 --jobs 24
python3 src/calibration/incremental_check.py results-incremental-check --jobs 60
python3 src/calibration/incremental_report.py results-incremental-check experiments/analytical/incremental-check
python3 src/calibration/incremental_plots.py
```

The check screens candidate weights on three machines before evaluating
survivors on four to seven. The plotting script expects the selected
weights above. See the [earlier sweep](../low-v/README.md) for the broader grid.
