# STOP benchmark profiles

Each directory is named by GPU UUID. Each measurement includes the host CPU and GPU contribution to energy. Differences reflect the complete machine and its operating conditions.

| Profile | Directory |
|---|---|
| Desktop-JPM, RTX 2060 | [GPU-c8e94412](GPU-c8e94412-07c5-77cb-1a2d-a411dd8a9f9c/) |
| Alienware, RTX 3070 Laptop | [GPU-038480d9](GPU-038480d9-4bc7-45ad-b575-04d3fb9fb56f/) |
| Reference, RTX 3080 | [GPU-4a363af0](../energy/) via a relative symlink to the existing reference profile |

Within each directory use `yolo/demands.json` or `whisper/demands.json` alongside `measurement.json`. The local progress logs are ignored by Git. Match YOLO records by image path and Whisper records by demand ID and audio hash. Sample the same request across profiles and use the selected machine's own prediction, time and energy.

[summary.csv](summary.csv) contains one row per machine and model. All joule totals combine GPU and CPU package only. Incremental totals subtract the loaded idle baseline. The laptop platform counter is recorded separately. Signed incremental GPU readings are preserved. Prediction differences count exact label or raw transcript differences, including punctuation. Scores are YOLO accuracy or mean clipped word accuracy in percent.

The mean, median and maximum times in milliseconds use `inference_time_ms`, the single-profile simulator input. The reference profile reused timings from an earlier pass. The two portable profiles timed each request locally before energy collection. For a common repeated-inference comparison, `mean_burst_ms` averages each record's `1000 * energy.window_s / energy.repetitions` with equal weight per demand. This uses the same burst as the energy reading. For Whisper Tiny and Small on the RTX 3080, these measurements differ substantially from the earlier timings. Heterogeneous STOP runs use the repeated-inference timing. Keep these timing protocols separate when reporting latency.
