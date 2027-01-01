# STOP calibration pilots

These are in-sample pilots with measured execution costs. Each run has 300 one-second
rounds. For every combination of workload and load, the same three seeds (17–19)
are used for all K from 3 to 7, V in {25, 250, 2500} and gross or incremental energy.
Each seed shuffles countries once and rotates the profile sequence by one position
relative to the preceding seed. Increasing K appends a machine while retaining
the earlier sites and profiles. The three seeds vary demand and geography together.
They do not isolate the effect of country placement.

## Reference conditions

[scenarios.json](scenarios.json) lists the **inclusive** arrival range, carbon
budget in gCO2e per machine per second, and mean batch response target in seconds.
The runner adds one to the upper bound for the simulator's exclusive CLI argument.
These are empirical scenarios following the paper's fleet sizes and time scale.
The numerical arrival ranges and budgets differ from Figures 1–4.

- Average burst seconds and gross GPU plus CPU package joules over all variants
  and three hosts with equal weights. Let these means be s and e.
- Use five reference machines and reference capacity 5/s. Round 80% and 150%
  of this to the nearest integer mean arrival count N, with a minimum mean of 11.
  Draw uniformly from 10 through 2N−10. The labels low and high are relative to
  the reference fleet. Smaller fleets can be overloaded even in the low scenario.
- Carbon budget = N/5 × e × mean country intensity × mean configured PUE / 3,600,000.
  The same gross-derived budgets apply to both modes. Incremental mode changes
  both the scheduler's energy estimates and the realized emissions.
- Response budget = N/5 × (s + mean bytes × mean seconds per byte) + mean one-way
  propagation. Average reciprocal bandwidth over all trace steps and sites.
  This reference assumes a balanced batch without prior backlog.
- Keep the original scaling and dataset-derived performance targets. Hardware
  rates and budgets use the full datasets. These runs cannot establish
  out-of-sample performance or long-run stability.

## Reproduce

From the repository root with HiGHS and nlohmann-json available to CMake, run

```bash
cmake -S . -B build-sweep -DCMAKE_BUILD_TYPE=Release
cmake --build build-sweep -j 4
ctest --test-dir build-sweep --output-on-failure
python src/calibration/sweep.py --output results-pilots --modes gross incremental --jobs 4
python src/calibration/summarize.py results-pilots/runs.csv --out results-pilots/summary.csv
```

Choose a fresh output directory. Detailed configs, logs and per-round files go
there. The saved pilots ran the modes separately with 24 workers. Runtime
measurements depend on concurrent load and hardware.

[Runs](runs.csv) reports acceptance as total assigned divided by total arrivals,
score weighted by assigned counts, and the worst machine's time-average carbon
and response (including idle rounds) separately. Each check uses the exact
finite-horizon target, without a tolerance. Performance compares the unscaled
score with the original target. The internal queue still uses scaled scores.
[Summary](summary.csv) averages per-run values over seeds. The three check
columns and all_ok are counts of passing runs. A passing run can still have
positive final backlog.

| V | Gross acceptance | Gross all checks | Incremental acceptance | Incremental all checks |
|---:|---:|---:|---:|---:|
| 25 | 56.56% | 35/60 | 61.63% | 59/60 |
| 250 | 64.86% | 14/60 | 69.79% | 31/60 |
| 2500 | 73.61% | 5/60 | 76.98% | 18/60 |

These acceptance percentages weight each scenario, fleet size and seed equally.
No tested V passed all runs. V=25 is the most conservative tested starting point.

## Solver implementation

Earlier code rounded the LP solution before testing for fractional assignments.
On some inputs this assigned one arrival twice. These pilots check the raw
solution first. For fractional solutions with up to ten machines we solve
the same binary objective by enumerating active machine subsets, then taking
the cheapest negative-cost assignment per arrival within each subset. Larger
fleets use HiGHS integer optimization for fractional solutions. This replaces
the previous unreachable fallback and differs from the paper's fallback
procedure. Do not use these timings to claim replication of that procedure.

## Diagnostics over 300 rounds

Reproduce [diagnostics.csv](diagnostics.csv) from the detailed logs with

```bash
python src/calibration/diagnose.py results-pilots/runs.csv results-pilots --out results-pilots/diagnostics.csv
```

For separate output roots, use the gross root as the second positional argument
and pass the incremental root with `--incremental-root`. Join the two CSV files
on scenario, mode, seed, K and V. Suffixes 0, 100 and 200 mark the starting
round of each 100-round window. Carbon and delay give signed percent over
budget for the worst machine in each window. Shortfall is target minus served
score in percentage points. Q_s, Z and W average the per-round fleet maximum
over the window, with Q converted to seconds. Y averages the global queue.

Each cell below gives the number of failures out of 60 runs, followed by
median and maximum excess among failures. Checks can overlap.

| V | Energy | Carbon (%) | Response (%) | Score (pp) |
|---:|---|---|---|---|
| 25 | gross | 24 (2.43, 7.86) | 0 | 2 (0.045, 0.085) |
| 25 | incremental | 0 | 0 | 1 (0.177, 0.177) |
| 250 | gross | 34 (2.83, 9.93) | 28 (0.99, 3.60) | 23 (0.445, 1.177) |
| 250 | incremental | 2 (0.78, 1.21) | 22 (1.48, 3.12) | 21 (0.380, 0.907) |
| 2500 | gross | 40 (5.25, 27.58) | 44 (5.16, 10.96) | 28 (1.360, 2.154) |
| 2500 | incremental | 4 (0.34, 1.15) | 37 (6.48, 11.41) | 26 (1.306, 1.940) |

At V=25, 18 of 24 gross carbon failures also exceeded budget over rounds
200–299. Seed 18 accounts for 17 of the 24 full-run failures. Median gross
window means for Q_s were 8.54, 8.65 and 8.65 seconds. For Z they were
900, 921 and 941, for W 659, 692 and 689, and for Y 46, 45 and 49.
These medians can hide individual trends. The horizon cannot establish stability.

### Performance weighting

The four failure flags test a positive cumulative deficit before queue clipping.
Raw uses the original percentage scores and scaled uses the piecewise mapping.
The normalized versions divide each round's deficit by that round's arrivals.
These comparisons hold assignments fixed. They do not predict the assignments
that a different controller would produce.

- 97.2% of active YOLO model-round means and 80.8% of Whisper means fell
  outside the interpolation ranges. Scaling alone changed one full-run
  pass/fail result without arrival normalization and zero with normalization.
- Arrival normalization on raw scores changed 57 of 360 results. In all 57
  the served-demand score missed target while the normalized deficit was
  nonpositive. This happened in 3, 43 and 11 runs at increasing V.
- Equation 20 uses arrivals and P_avg. The simulator retains arrivals and
  uses a fixed positive denominator of 50 for scaled scores. The solver
  weights Y by 1000 versus 100 in the queue update. In particular, substituting
  the scaled YOLO target of −65.73 as denominator would reverse the sign.
  Report both metrics when retaining the paper's arrival weighting. To target
  equal weight per served demand, use a fixed reference arrival count and
  one positive linear slope per task in both the solver and queue update.

## Smaller V and equal demand weights

The [comparison](small-v/comparison.csv) covers 480 pairs with the same seeds,
fleets and budgets, reusing 120 baseline V=25 runs. See the [paired runs](small-v/paired.csv)
and [machine counts by country and GPU](small-v/carbon.csv).

The simulator defaults to `--performance_weighting arrival`. The optional
`--performance_weighting served` uses raw percentages and a fixed divisor in
both STOP and Y. For a round with N served demands and total observed score S,
the change before clipping Y is

    100 × slope × (N × target − S) / (50 × mean_arrivals)

The mean is the midpoint of the inclusive uniform arrival range. The slope
between the outer anchors is 9.9 for YOLO and 33 for Whisper. This preserves
amplification while giving every served demand equal weight across rounds.
The objective retains the existing extra factor of ten. Both the scaling and
arrival denominator change together in this comparison. The cumulative
unclipped deficit and the served score agreed on pass/fail for all 480 served
runs. This does not imply a zero final Y.

At V=5 with served weighting, 40/60 gross and 60/60 incremental runs passed
all checks. Every gross failure was carbon-related. Across all 960 runs,
only RTX 3080 replicas in Italy, the Netherlands and the UK exceeded carbon
budgets. The RTX 3080 also appeared in France and Spain. The placements
are unbalanced and cannot isolate hardware effects from geography.

Reproduce from the project root using fresh output directories.

```bash
python src/calibration/sweep.py --output results-arrival --values 1 5 10 25 --modes gross incremental
python src/calibration/sweep.py --output results-served --values 1 5 10 25 --modes gross incremental --performance-weighting served
python src/calibration/compare.py --arrival results-arrival --served results-served --out results-comparison
```

## Carbon diagnosis at V=5

The [rotation study](small-v/rotations.csv) combines the 60 gross served-weight
runs with two further hardware rotations per run. Each site receives all three
profiles at fixed seed, K, PUE, country and budgets. Rotating the entire fleet
also changes the competing machines. These are simulated replicas of measured
hosts, so differences cannot be attributed to the GPU alone.

| Site | RTX 3080 replicas exceeding budget / tested |
|---|---:|
| Germany | 26/48 |
| United Kingdom | 24/52 |
| Italy | 15/40 |
| Netherlands | 12/36 |
| Spain | 5/44 |
| Austria | 0/36 |
| France | 0/44 |

Across 180 runs, 67 had at least one carbon violation. By profile the counts
were 82/300 for RTX 3080, 0/300 for RTX 2060 and 0/300 for RTX 3070.
Median excess among failing machines was 1.58%, with a maximum of 7.95%.
The GFLOP-based estimate applied to the same assignments exceeded measured
total emissions on all 82. The script checks the logged joule conversion and
carbon queue recurrence in every round.

When a machine has zero Q, W and Z, STOP chooses the fastest such machine
and sends the entire batch to its largest model. This bypasses the LP and V.
Among failing machines, the median fraction of emissions from these rounds
was 93.84%. In 25 cases these batches alone exceeded the 300-round budget.
The full energy for each batch is charged on assignment. The largest model
on the RTX 3080 host averages 170.88 J for Whisper and 2.40 J for YOLO,
versus 57.10 J and 0.76 J on the RTX 3070 host.

All failing queues returned to zero at least once after 232 rounds or later.
In the worst case (rotation 1, seed 18, Whisper-high, K=4, Germany), round
291 assigned 30 demands to Whisper large and consumed 39.55 slots of carbon
budget. Eight idle slots remained on that host. Its final Z/100 was 30.55,
while its net excess was 23.86 budget slots because earlier unused credits
are discarded. These end effects can recur. They do not prove instability.

In the CSV, ratios divide emissions by the budget for the corresponding
period. The last zero counts completed rounds and debt and excess use units
of one round's carbon budget. Reproduce after the served sweep above with

```bash
python src/calibration/rotate.py results-carbon-rotations
python src/calibration/carbon.py results-served results-carbon-rotations --out rotations.csv
```
