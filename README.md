# Sustainable Geo-Distributed AI Inference


### Installing Highs solver
```
git clone https://github.com/Microsoft/vcpkg.git
cd vcpkg
./bootstrap-vcpkg.sh
export PATH="$PATH:$(pwd)"
./vcpkg install highs nlohmann-json
```

### Running STOP
Clone the repository and then run the following commands:
```
mkdir build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=~/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build .
cd ..
./build/STOP --method STOP --model_name Yolo --n_machines 3 --max_demands_per_round 1000 --seed 0 --C_avg 0.001 --R_avg 2 --V 500
```

### Heterogeneous STOP replay

Run from the repository root. This example uses illustrative constraints.

```bash
./build/STOP --method STOP --model_name Yolo --n_machines 3 \
  --hardware_profiles json_demands/hardware/profiles.json --execution gross \
  --min_demands_per_round 10 --max_demands_per_round 20 --seed 17 \
  --C_avg 0.0002 --R_avg 0.15 --V 250
```

Choose `Whisper` or `Whisper3` for audio and `incremental` for idle-adjusted
energy. The profile option is exclusive to STOP and replaces `--demands_json`.
The default execution mode for profiles is gross.

[profiles.json](json_demands/hardware/profiles.json) lists machines in order,
cycling for extra machines. Each site receives one profile. The default first
three sites pair Austria with the RTX 2060, France with the RTX 3070 Laptop,
and Germany with the RTX 3080. These are simulation placements. Permute the
machine list to separate hardware effects from geographic effects.
Profile directories are relative to the configuration file.

The RTX 3080 reference supplies the shared seeded demand stream. The dispatcher
sees input dimensions or duration and transfer bytes. It estimates work with
the analytical model and uses the model's fixed accuracy estimates. Profiles
are joined by image path or demand ID with input metadata validation.

Each profile needs a `dispatcher` entry in profiles.json with positive
`gflops_per_second` and `power_w`. The estimated cost in Wh/GFLOP is power
divided by 3,600 times capacity. These nominal GPU estimates are the same in
gross and incremental mode. They can differ substantially from effective
inference rates and measured GPU plus CPU package energy.

| Profile | GFLOP/s | Watts |
| --- | ---: | ---: |
| [RTX 2060](https://www.techspot.com/specs/gpu/188332-nvidia-geforce-rtx-2060-6gb.html) | 6450 | 160 |
| [RTX 3070 Laptop](https://www.nvidia.com/en-us/geforce/laptops/30-series/) | 13209.6 | 85 |
| [RTX 3080](https://www.techspot.com/specs/gpu/223293-nvidia-geforce-rtx-3080.html) | 29770 | 320 |

The laptop estimate uses 5,120 cores, two operations per cycle and the low
end of the published boost range (1.29 GHz), with the host's 85 W power cap.
Earlier saved 30-seed results used profiled GFLOPs and empirical rates.
New configurations record `dispatch_estimator: analytical`. The threshold
runner reuses the previously calibrated budgets from experiments/thresholds/scenarios.json
without refitting on replay data. Those budgets remain in-sample.

After assignment STOP uses the selected host's own score, energy and
`energy.window_s / energy.repetitions` seconds for queue feedback. This
timing matches the energy burst across all three profiles. Config logs store
the machine order, nominal rates and sites. Each round logs zero-based
`assignments` triples [reference row, machine, model] for served requests.
Repeated triples are possible with replacement. Hardware order and energy
mode are included in the output path.

### Single-profile measured execution

From the repository root, run a measured simulation with

```bash
./build/STOP --method STOP --model_name Yolo --n_machines 3 --max_demands_per_round 100 --seed 17 --C_avg 0.001 --R_avg 2 --V 250 --demands_json json_demands/energy/yolo/demands.json --execution gross
```

For Whisper, use `--model_name Whisper` and `json_demands/energy/whisper/demands.json`.
The default `--execution auto` selects gross energy when the dataset contains energy
records. Synthetic and original datasets use the analytical model. Explicit
`gross` and `incremental` modes require complete per-model energy and latency.
Use `--execution analytical` to run a comparison with the same sampled demands.

The scheduler estimates costs from GFLOPs and simulated machine parameters.
After assignment, each machine replays the same RTX 3080 benchmark profile,
without hardware-specific rescaling. This is a reference-machine experiment.
The Li2024 solver's internal multiplier estimates remain analytical.
Each round logs the assigned sum of GPU and CPU package joules in `energy_j_k`
and serial processing seconds from the original `inference_time_ms` in
`inference_s_k`. Incremental mode uses the idle-adjusted component sum.
Carbon in grams equals joules times PUE times carbon intensity divided by
3,600,000. Response time adds transfer, propagation and queued work to service
time. For a one-second slot, the backlog carries remaining service time forward
in equivalent GFLOPs at each machine's capacity. STOP updates its carbon and
delay queues from the logged observations. Measured runs use separate
`execution=gross` and `execution=incremental` result directories.

### GÉANT network scenario for STOP

STOP uses `geant_residuals.json` and `geant_residuals.sites.json` by default.
The previous `residuals.json` is retained for comparison. Its parser included
XML identifiers as traffic and divided rates by 900. Do not use it as a
validated bandwidth trace. Override the new paths with `--residuals_json`
and `--sites_json`. The other algorithms retain their original network model.

The [TOTEM dataset](https://totem.info.ucl.ac.be/dataset.html) gives anonymized
traffic rates in kbps over 15-minute bins. We use the first 300 sorted files,
convert kbps to bps and treat missing pairs as zero. Each one-second simulation
round uses the next traffic snapshot, so this is a time-compressed scenario.
The 23 anonymized router IDs cannot be directly associated with the 27 nodes of
the [2001 topology](https://raw.githubusercontent.com/mroughan/InternetTopologyZoo/master/gml/Geant2001.gml).
The explicit scenario in `src/geant_scripts/scenario.json` pairs routers by
descending total off-diagonal traffic (sent plus received over these 300 files)
with nodes by descending total incident capacity, breaking capacity ties by GML
order. These are modeled locations. Loads follow minimum-hop routes with
independent directional capacity. We use the minimum remaining rate on each
route from Switzerland. The trace models background traffic and does not
simulate contention between STOP transfers on shared links.

The site metadata gives path length as the sum of great-circle hop distances.
STOP rounds to the nearest km and assumes 200,000 km/s one-way fiber propagation
with zero extra fixed delay. Actual fiber routes and router delays are unknown.
Static 2024 lifecycle emissions factors in gCO2e/kWh come from
[Ember via Our World in Data](https://ourworldindata.org/grapher/carbon-intensity-electricity.csv).
They define a separate scenario year from the historical traffic. Sites are
assigned alphabetically, cycling for more than seven machines with independent
replica links. See `country_k`, `CI_k`, `D_k` and `sites` in config.json and
`B_k` in each round (bytes/s).

To reproduce the trace, extract the [TOTEM v2 archive](https://totem.run.montefiore.uliege.be/files/data/traffic-matrices-anonymized-v2.tar.bz2)
and download the GML above under `geant/`, then run

```bash
python src/geant_scripts/dynamic_bandwidth_residual.py --topology geant/Geant2001.gml \
  --tm-glob 'geant/traffic-matrices/IntraTM-*.xml' --n-steps 300 \
  --mapping src/geant_scripts/scenario.json
```

### Sampling demands from JSON

Pass `--demands_json /path/to/demands.json` together with `--model_name Yolo`,
`--model_name Whisper`, or `--model_name Whisper3` to sample the empirical
workload instead of generating synthetic input sizes.
The file is loaded once. Each timestep draws `n_demands` entries uniformly with
replacement using the simulation seed; repeated entries are allowed within and
across rounds. Without this argument, the existing synthetic workloads are used.

For YOLO, the JSON must be a non-empty array with one entry per image:

```json
[
  {
    "image": "data/animals/complete/val/Bear/example.jpg",
    "width": 1920,
    "height": 1080,
    "input_bytes": 345678,
    "models": {
      "nano": {"gflops": 12.3, "correct": true},
      "medium": {"gflops": 28.7, "correct": true},
      "large": {"gflops": 51.2, "correct": false}
    }
  }
]
```

These costs are illustrative. Width and height must be positive integers;
`input_bytes` and all three `gflops` values must be finite and positive.
`get_sizes` returns width times height, `get_sigma` returns transfer bytes, and
`get_omega` estimates nano/medium/large GFLOPs from the pixel count using the original polynomials.
Specify bytes for the representation actually transmitted, and GFLOPs for the
input after the model's preprocessing. No image files are opened at runtime.
Each model entry must also provide an observed outcome. In priority order, the
loader accepts a numeric `performance` on a 0–100 scale, compares its
`predicted_label` to the record's `ground_truth_label`, or reads its boolean
`correct`. Label comparison uses exact string equality. Confidence and timing
fields are optional and unused. Outcomes are retained with the sampled demand.
For Whisper, use one entry per audio clip, with `duration_seconds`, `input_bytes`,
and four model costs in **tiny/small/medium/large** order, matching the existing
four-model implementation:

```json
[
  {
    "audio": "data/audio/example.wav",
    "duration_seconds": 12.25,
    "input_bytes": 392000,
    "models": {
      "tiny": {"gflops": 10.0, "performance": 93.0},
      "small": {"gflops": 20.0, "performance": 94.0},
      "medium": {"gflops": 30.0, "performance": 95.0},
      "large": {"gflops": 40.0, "performance": 96.0}
    }
  }
]
```

The audio costs above are illustrative, and must describe the full clip rather
than a single processing segment. Duration must be finite and positive.
`get_sizes` rounds duration up to integer seconds to preserve its existing
interface. `get_sigma` returns the transmitted byte count. The original Whisper
formula uses floor(integer seconds / 30) + 1 segments. `Whisper3` uses
tiny/small/medium. `WhisperPaper` interprets the same three historical cost
coefficients as Tiny/Base/Small. This mapping is an assumption from the
original notebook. The dispatcher uses the analytical queue normalization.
The loader still validates recorded GFLOPs for file compatibility.

The JSON loader and accessor tests can be run independently of the simulator:

```bash
cmake --build build --target test_json_demands
ctest --test-dir build --output-on-failure
```


### Ground-truth performance feedback

The dispatcher uses the nominal percentages below. The target defaults to
the model's configured value and can be overridden with `--P_avg` for STOP.
With `--performance_weighting served`, STOP uses raw score differences with
a constant amplification and a fixed mean arrival count. Each assignment
has equal weight. The following scaling applies to arrival weighting.

STOP scales expected scores, the target, and achieved per-model batch averages
using the same piecewise linear function, with linear extrapolation outside the
anchors (no clamping):

| Family | Raw percentage → scaled score |
| --- | --- |
| YOLO | 85 → 1, 90 → 50, 95 → 100 |
| Whisper | 93 → 1, 94 → 33, 95 → 66, 96 → 100 |
| Whisper3 | 93 → 1, 94 → 50, 95 → 100 |

After scheduling, each model's accuracy is averaged over its assigned demands.
The feedback deficit is `sum_j count_j * (scaled_target - scale(achieved_j))`.
Models with zero assignments contribute zero. `performance` logs overall raw
achieved performance; `performance_j` logs raw per-model means, using JSON null
when no demands were assigned. `x_at_delta` logs the deficit.
The STOP objective and accuracy queue use a fixed positive normalization of 50;
an extrapolated target can be zero or negative, so dividing by that target would
be invalid or reverse the feedback sign. The original accuracy weight remains.
This per-model scaled constraint differs from a constraint on overall raw
accuracy, because slopes vary between interpolation segments.

Whisper may provide a task-specific numeric `performance` (higher is better)
instead of exact transcript-match correctness. The example percentages are
illustrative. A transcription metric and its normalization must be chosen before
creating those values; the loader does not calculate WER or normalize transcripts.

`--min_demands_per_round` defaults to **10**. Arrival counts are sampled uniformly
from `[min_demands_per_round, max_demands_per_round - 1]`, so the maximum must
exceed the minimum. Pass `--min_demands_per_round 0` for the earlier arrival range.
At least ten arrivals does not guarantee ten assignments per model: singleton
model groups and extrapolated scores remain possible.


### Exporting YOLO demands

`src/yolo/save_json.py` trains and benchmarks nano, medium, and large classifiers
by default, then writes `json_demands/yolo/demands.json` in the simulator schema.
It also retains `predictions/n.json`, `predictions/m.json`, `predictions/l.json`
and per-model CSVs under `metrics/`. Install `requirements.txt`, including Pillow and
`ultralytics-thop`, in the environment used for training/inference.

```bash
python src/yolo/save_json.py --data data/animals/complete --epochs 10 --imgsz 224
```

To export existing trained checkpoints without training again:

```bash
python src/yolo/save_json.py --skip-train --data data/animals/complete --imgsz 224 \
  --weights n=runs_yolo/n_all/weights/best.pt m=runs_yolo/m_all/weights/best.pt l=runs_yolo/l_all/weights/best.pt
```

An optional `--device cpu` or `--device 0` applies to training, validation and
inference. `--size n` (or `m`, `l`) processes just one variant. After running each
variant separately with the same validation data and output directory, merge:

```bash
python src/yolo/save_json.py --merge-only --output-dir json_demands/yolo
```

Merging joins exact image paths and requires all three variants with matching
image metadata and no duplicates. Old prediction files without the new metadata
and GFLOPs must be regenerated. `s` is not included because the simulator currently
uses nano/medium/large.

`width` and `height` describe the original image; `input_bytes` is the compressed
file's byte count, assuming the dispatcher transmits that file. Each model result
contains the observed inference `input_shape`, GFLOPs, labels, correctness,
confidence, checkpoint path, device and measured `inference_time_ms`. The latter
includes the prediction call's preprocessing and postprocessing. GFLOPs are
profiled on a model copy using the actual tensor height/width, cached per shape,
and never inferred from wall-clock time. Profiling runs outside the measured
prediction interval and must return a finite, positive cost.

`--imgsz` defaults to 224 and is passed explicitly to training, validation, and
prediction. If preprocessing produces the same tensor size for every image,
GFLOPs are constant per model, even when original image resolutions differ.
Folder names under `val/` must exactly match the checkpoint's class names.

Exporter tests (no Ultralytics installation or model downloads required):

```bash
python -B -m unittest discover -s tests -p 'test_yolo_export.py' -v
```


### Exporting Whisper demands

`src/whisper/save_json.py` benchmarks LibriSpeech with **tiny, small, medium,
and large** and writes `json_demands/whisper/demands.json` for
`--model_name Whisper`. Model predictions and summaries are also saved separately.
It preserves manual FLAC decoding, English text normalization, long-form
transcription, and periodic resumable checkpoints from the original benchmark.
Dependencies include Transformers, Datasets, soundfile, jiwer, and a PyTorch
version exposing `torch.utils.flop_counter.FlopCounterMode`.

```bash
python src/whisper/save_json.py --dataset-config clean --split validation --device cuda --max-samples 10
```

Omit `--max-samples` for the full split. The first run loads/downloads LibriSpeech
and the pretrained checkpoints. English-only checkpoints are used where available;
`large` is `openai/whisper-large-v3`. Pass `--multilingual` to select multilingual
checkpoints for the smaller models.

To benchmark separately and merge later, use the same dataset, metric, device,
and configuration for each model:

```bash
python src/whisper/save_json.py --model-size tiny --max-samples 10
python src/whisper/save_json.py --model-size small --max-samples 10
python src/whisper/save_json.py --model-size medium --max-samples 10
python src/whisper/save_json.py --model-size large --max-samples 10
python src/whisper/save_json.py --merge-only
```

Merging joins stable dataset demand IDs and checks that all four models cover
exactly the same samples, transcripts, encoded-audio hashes, metadata and benchmark
configuration. Existing exports without the new fields must be regenerated.
`base`, `large-v2`, `large-v3`, and `turbo` remain available for standalone
benchmarks, but cannot replace the four canonical model entries during merging.
`--output` overrides a single-model prediction filename; merge-only expects the
standard `predictions/tiny.json`, `small.json`, `medium.json`, and `large.json`
paths under `--output-dir`. Summaries are written to `metrics/<size>.summary.json`.
A custom `--output` keeps its summary alongside that explicitly named file.

Each demand includes exact `duration_seconds`, compressed FLAC `input_bytes`,
sample rate and sample count. The bytes represent sending the original encoded
file, while timing starts after decoding and mono conversion. Each model result
contains its transcripts, normalized transcripts, raw WER, normalized exact-match
`correct`, inference time, GFLOPs, model ID and a numeric simulator `performance`.
The default score is **`100 * max(0, 1 - utterance_WER)`**. WER can exceed one;
only the performance score is clipped at zero, while raw WER remains unchanged.
Use `--performance-metric exact-match` for scores of 0 or 100 instead.
Because the loader prioritizes `performance`, it uses the chosen metric rather
than always treating an imperfect transcript as completely incorrect. This is
an average of per-utterance scores, not corpus-level word accuracy. Summaries
retain corpus WER and mean sample WER separately.

GFLOPs are counted during a **second, untimed, full transcription** with PyTorch's
`FlopCounterMode`. This includes the encoder and the autoregressive decoder,
including long-form processing for clips longer than 30 seconds. The measured
and profiled runs use greedy decoding with eager attention and must produce
identical transcripts. Cost varies with the actual generation path, rather than
being inferred from duration or wall-clock time. Multiplication plus addition
counts as two FLOPs. The counter reports theoretical costs for registered
operators; unsupported operations contribute zero, so this is a supported-operator
compute estimate, not a complete hardware instruction count. See the
[PyTorch FLOP counter documentation](https://docs.pytorch.org/docs/2.14/generated/torch.utils.flop_counter.FlopCounterMode.html).
Profiling adds another inference pass per clip; reported latency excludes it.

Resume validates a contiguous dataset prefix and compatible configuration/model.
Use a different output directory or `--no-resume` when changing the metric or
benchmark configuration. The script saves successful records on interruption
or error. `--merge-only` works without loading models or the dataset.

Whisper exporter tests, including a real PyTorch FLOP-counting check on a small
synthetic transcription function:

```bash
python -B -m unittest discover -s tests -p 'test_whisper_export.py' -v
```


### Running both exporters

```bash
./run_benchmarks.sh --device cuda --epochs 100
```

This runs the full Whisper validation split for all four models, then trains
YOLO nano/medium/large for up to 100 epochs each and exports the best checkpoints.
The defaults are 100 YOLO epochs, input resolution 224, and automatic device
selection. Both the standalone exporters and the runner write directly to this
layout, without duplicate merged datasets:

```text
json_demands/
├── yolo/
│   ├── demands.json
│   ├── predictions/           # n.json, m.json, l.json
│   └── metrics/               # n.csv, m.csv, l.csv
└── whisper/
    ├── demands.json
    ├── predictions/           # tiny.json, small.json, medium.json, large.json
    └── metrics/               # <size>.summary.json
```

YOLO checkpoints remain under `runs_yolo/`. Final datasets and metrics are tracked
in Git; intermediate predictions are ignored. `--output-dir` on either exporter
changes the root for that workload, retaining the same subfolder layout.
For the simulator use `--demands_json json_demands/yolo/demands.json` or
`--demands_json json_demands/whisper/demands.json`.
Whisper resumes compatible saved results; YOLO starts new training runs.

For a smaller run or to inspect commands without running models:

```bash
./run_benchmarks.sh --whisper-max-samples 10 --epochs 10
./run_benchmarks.sh --dry-run
```

Use `PYTHON=/path/to/python` for a shared environment, or set
`WHISPER_PYTHON` and `YOLO_PYTHON` separately. Both environments must already
contain their exporter dependencies. The runner checks these before starting
and stops if either exporter fails. `./run_benchmarks.sh --help` lists path,
device, and training options. Relative paths are resolved from the repository.

### Per-demand energy replay

Run from the repository root in the benchmark environment with `nvidia-ml-py` installed.
The replay uses the saved YOLO checkpoints, validation images (or `data.zip`),
and the original LibriSpeech audio and Whisper models. It checks the replayed
label or transcript before each measurement. Training and FLOP profiling are skipped.

```bash
conda activate stop
python -m src.measure_energy --check
python -m src.measure_energy --limit 2 --output-dir /tmp/stop-energy-pilot
python -m src.measure_energy
```

The check requires working CUDA and NVML cumulative energy on CUDA device 0,
plus read access to all detected Linux powercap RAPL energy counters. Ask the
server administrator for read access to the individual `energy_uj` files.
Run the benchmark as your normal user on an otherwise idle machine.
Use `--task yolo` or `--task whisper` to run a single workload.

The full run writes `json_demands/energy/{yolo,whisper}/demands.json` alongside
a sensor and source manifest in `measurement.json`. The original files stay intact.
Repeat the same command to resume from `progress.jsonl`. Use a fresh output directory
for a new experiment. Keep the datasets, checkpoints and software environment
unchanged when resuming.

Each `models.<size>.energy` includes the following fields.

- `gpu_j` is the [NVML cumulative energy](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) difference in joules per inference.
- `rapl_j` maps each [Linux powercap](https://docs.kernel.org/power/powercap/powercap.html) zone ID and name to joules per inference. A CPU package includes its core subzone. Adding them double counts energy.
- `cpu_package_j`, `cpu_cores_j` and `ram_j` sum the package, core and DRAM readings respectively across sockets. Missing domains are `null`.
- `measured_components_sum_j` adds GPU, CPU package and available DRAM energy. Core energy is used only if no package reading exists. This partial sum assumes the DRAM counter measures memory separately.
- `server_j` is reserved for a whole-server meter and remains `null` with the current sensors.
- `repetitions` and `window_s` describe the measured burst. After one untimed check, the same input runs synchronously at least three times and for at least one second (adjust with `--seconds`). Each counter difference is divided by the actual repetition count.

The existing joule fields report gross device energy. After the first warmup
for each loaded model, the script waits five seconds and samples idle power
for ten seconds (adjust with `--idle-seconds`). The `idle` object records
`gpu_w`, each zone in `rapl_w`, and the actual idle `window_s`.
The `incremental` object repeats the joule fields after subtracting each
component's idle watts times the inference burst's `window_s / repetitions`.
Negative estimates are retained to expose baseline drift and measurement noise.
Resuming recalibrates each reloaded model and preserves completed records.
Use a fresh output directory for runs made before idle calibration was added.

Other activity can affect both measurements. They do not measure
whole-server wall energy. Memory is reported separately only when a dedicated zone
exists. Use a metered power feed or supported management controller to measure
the whole machine. For a pilot, compare repeated runs with longer windows to
check stability before launching a full replay.

### Collecting another hardware profile

Use the portable folder containing the two original demands files under
`json_demands`, the original validation images at their relative paths,
LibriSpeech FLAC inputs under `audio/`, and model weights under `weights/`.
The three YOLO checkpoints are named nano.pt, medium.pt and large.pt.
Whisper uses local tiny, small, medium and large snapshot directories.
The portable copy includes `src/measure_energy.py`, both save_json.py modules,
`run_profile.sh`, `requirements-profile.txt` and SHA256SUMS.

On each host with Python 3.12 and venv, from the portable folder run

```bash
bash run_profile.sh setup
bash run_profile.sh pilot
bash run_profile.sh full
```

Setup checks file integrity, installs dependencies and checks sensors. Use
`bash run_profile.sh check` to repeat the sensor check. Request read access to
the RAPL energy files if needed. Keep machines plugged in, with stable power
settings and no competing workloads. The pilot measures two inputs per task.
Full runs resume in `json_demands/hardware/<GPU UUID>/<task>/`.
Copy back the demands.json and measurement.json pairs with the UUID directory.
Keep the progress.jsonl files on each host for recovery.

Local profiling times a synchronized inference and records local predictions
before the energy burst. GFLOPs are reused for identical architecture and
decoding, with a fresh Whisper profile for changed transcriptions.
Match by image path or demand_id across profiles. Verify identical sensor
coverage before comparing component sums. A separate DRAM zone, when present,
adds energy to the sum. For the RTX 3080 baseline use GPU plus CPU package
consistently across hosts. Use `--hardware_profiles` for a mixed fleet as described above.

### Calibration experiments

See the [three-to-seven machine sweep](experiments/calibration/README.md) for reproducible pilot settings, results, and solver notes.

See the [measured STOP runs with the thresholds of Figures 1–4](experiments/paper/README.md) for the Tiny/Base/Small configuration.

For the latest incremental results, see the [combined fleet and worst-machine plots](experiments/analytical/incremental-check/combined.pdf) and [reproduction steps](experiments/analytical/incremental-check/README.md).

### Whisper Base hosts

The optional launch and collection helpers use SSH aliases `Desktop-JPM` and
`Alien-1` for the RTX 2060 and RTX 3070 Laptop. Configure these in your SSH
config or set `STOP_2060_HOST` and `STOP_3070_HOST` to SSH destinations
such as `user@host`. The launcher verifies hostnames and GPU identifiers.
The committed measurements suffice for replay without remote access.
