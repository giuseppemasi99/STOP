"""Replay saved STOP demands on CUDA and append per-query NVML and RAPL energy."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.whisper import save_json as whisper
from src.yolo import save_json as yolo


def rapl_zones(root=Path("/sys/class/powercap")):
    zones = {}
    for path in sorted(root.glob("*-rapl:*")):
        if (path / "energy_uj").exists():
            key = f"{path.name}/{(path / 'name').read_text().strip()}"
            zones[key] = (path / "energy_uj", int((path / "max_energy_range_uj").read_text()))
    return zones


def check_sensors(zones, nv, torch):
    errors = []
    if not zones:
        errors.append("No Linux RAPL energy counters found")
    for name, (path, limit) in zones.items():
        try:
            print(name, int(path.read_text()), "uJ", "range", limit)
        except OSError as exc:
            errors.append(str(exc))
    try:
        nv.nvmlInit()
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable")
        else:
            # CUDA_VISIBLE_DEVICES can reorder NVML indices.
            uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
            handle = nv.nvmlDeviceGetHandleByUUID(uuid)
            print(uuid, nv.nvmlDeviceGetTotalEnergyConsumption(handle), "mJ")
    except nv.NVMLError as exc:
        errors.append(f"NVML cumulative energy unavailable: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    return handle


def component_summary(gpu_j, zones):
    """Aggregate named RAPL domains while keeping overlapping counters separate."""
    packages, cores, memory = [], [], []
    for key, value in zones.items():
        name = key.rsplit("/", 1)[-1].lower()
        if name == "package" or name.startswith("package-"):
            packages.append(value)
        elif name in ("core", "cores"):
            cores.append(value)
        elif name == "dram":
            memory.append(value)
    return {
        "cpu_package_j": sum(packages) if packages else None,
        "cpu_cores_j": sum(cores) if cores else None,
        "ram_j": sum(memory) if memory else None,
        "server_j": None,  # Reserved for a dedicated whole-machine meter.
        "measured_components_sum_j": gpu_j + sum(packages or cores) + sum(memory),
    }


def counter_window(work, synchronize, gpu_mj, zones):
    """Measure a burst. Counter reads, warmup and dataset loading stay outside the loop."""
    def snapshot():
        return {key: int(path.read_text()) for key, (path, _) in zones.items()}

    synchronize()
    before = snapshot()
    start_gpu = gpu_mj()
    start = time.perf_counter()
    count = work(start)
    elapsed = time.perf_counter() - start
    gpu_delta = gpu_mj() - start_gpu
    after = snapshot()
    if gpu_delta <= 0:
        raise RuntimeError("NVML counter stalled or reset. Check GPU selection and measurement duration.")
    components = {}
    for name, (_, limit) in zones.items():
        delta = after[name] - before[name]
        if delta < 0:
            delta += limit  # At most one wrap per short burst.
        if delta < 0 or (delta == 0 and not name.endswith(("/uncore", "/psys"))):
            raise RuntimeError(f"Stalled or invalid RAPL counter: {name}")
        components[name] = delta / 1e6
    return count, elapsed, gpu_delta / 1000, components


def idle_power(synchronize, gpu_mj, zones, seconds):
    synchronize()
    time.sleep(5)  # Let clocks settle after model loading and warmup.
    _, elapsed, gpu, rapl = counter_window(lambda _: time.sleep(seconds), synchronize, gpu_mj, zones)
    return {"window_s": elapsed, "gpu_w": gpu / elapsed,
            "rapl_w": {key: value / elapsed for key, value in rapl.items()}}


def measure(query, synchronize, gpu_mj, zones, min_seconds, idle=None):
    def burst(start):
        count = 0
        while count < 3 or time.perf_counter() - start < min_seconds:
            query()
            synchronize()
            count += 1
        return count

    count, elapsed, gpu, rapl = counter_window(burst, synchronize, gpu_mj, zones)
    gpu_j = gpu / count
    components = {key: value / count for key, value in rapl.items()}
    result = {"repetitions": count, "window_s": elapsed,
              "gpu_j": gpu_j, "rapl_j": components, **component_summary(gpu_j, components)}
    if idle is not None:
        duration = elapsed / count
        net_gpu = gpu_j - idle["gpu_w"] * duration
        net_rapl = {key: value - idle["rapl_w"][key] * duration for key, value in components.items()}
        result["idle"] = idle
        result["incremental"] = {"gpu_j": net_gpu, "rapl_j": net_rapl,
                                 **component_summary(net_gpu, net_rapl)}
    return result


def image_path(row, archive, temp):
    path = Path(row["image"])
    if not path.is_file():
        if archive is None:
            raise FileNotFoundError(path)
        # Extract just the requested input outside the measured interval.
        target = Path(temp) / path.name
        target.write_bytes(archive.read(path.as_posix()))
        path = target
    if path.stat().st_size != row["input_bytes"]:
        raise ValueError(f"Image size changed: {path}")
    return str(path)


def timed_prediction(query):
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    result = query()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def yolo_queries(rows, size, local=False):
    from ultralytics import YOLO

    info = next(row["models"][size].copy() for row in rows if "energy" not in row["models"][size])
    checkpoint = f"weights/{size}.pt" if local else info["checkpoint"]
    model = YOLO(checkpoint)
    warmed = False
    with TemporaryDirectory() as temp:
        archive = ZipFile("data.zip") if Path("data.zip").exists() else None
        try:
            for index, row in enumerate(rows):
                record = row["models"][size]
                if "energy" in record:
                    continue
                if record["checkpoint"] != info["checkpoint"] or record["input_shape"] != info["input_shape"]:
                    raise ValueError("Mixed YOLO checkpoints or input shapes")
                path = image_path(row, archive, temp)

                def predict(path=path):
                    return model.predict(source=path, imgsz=info["input_shape"][-1],
                                         device=0, verbose=False, augment=False)[0]

                if local:
                    if not warmed:
                        predict()
                        warmed = True
                    result, ms = timed_prediction(predict)
                    label = result.names[int(result.probs.top1)]
                    record.update(predicted_label=label, correct=label == row["ground_truth_label"],
                                  confidence=float(result.probs.top1conf), inference_time_ms=ms,
                                  checkpoint=checkpoint, device=str(model.predictor.device))
                else:
                    result = predict()
                if model.predictor.device.type != "cuda" or result.names[int(result.probs.top1)] != record["predicted_label"]:
                    raise RuntimeError(f"YOLO device or prediction mismatch at {row['image']}")
                yield index, predict
        finally:
            if archive:
                archive.close()


def whisper_queries(rows, size, local=False):
    from datasets import Audio, load_dataset

    config = rows[0]["benchmark_config"]
    dataset = None if local else load_dataset(config["dataset"], config["dataset_config"], split=config["split"])
    if not local:
        dataset = dataset.cast_column("audio", Audio(decode=False))
    model = rows[0]["models"][size]["model"]
    device, dtype, _ = whisper.select_device("cuda")
    if str(dtype) != config["dtype"]:
        raise ValueError("Whisper dtype mismatch")
    asr = whisper.create_asr_pipeline(f"weights/{size}" if local else model, device, dtype)
    warmed = False
    asr.model.eval()
    options = {"do_sample": False, "num_beams": 1, "temperature": 0.0}
    if not model.endswith(".en"):
        options.update(language="english", task="transcribe")
    for index, row in enumerate(rows):
        record = row["models"][size]
        if "energy" in record:
            continue
        example = {"audio": {"path": str(Path("audio") / row["audio"])}} if local else dataset[row["dataset_index"]]
        waveform, rate, meta = whisper.extract_audio(example)
        if (meta["audio_sha256"] != row["audio_sha256"] or record["model"] != model
                or config != row["benchmark_config"]):
            raise ValueError(f"Whisper input or configuration changed at {row['demand_id']}")

        def predict(audio={"array": waveform, "sampling_rate": rate}, duration=meta["duration_seconds"]):
            return whisper.transcribe_audio(asr, audio, duration, options)[0]["text"].strip()

        if local:
            from jiwer import wer
            if not warmed:
                predict()
                warmed = True
            text, ms = timed_prediction(predict)
            normalized = whisper.normalize_text(asr.tokenizer, text)
            metrics = whisper.outcome_metrics(record["normalized_reference"], normalized,
                                              config["performance_metric"], wer)
            if text != record.get("predicted_transcript"):
                # Different decoding lengths can change the operation count.
                profiled, _, _, cost = whisper.benchmark_query(
                    asr, {"array": waveform, "sampling_rate": rate}, meta["duration_seconds"], options, "cuda")
                if profiled["text"].strip() != text:
                    raise RuntimeError("Whisper output changed between measurements")
                record["gflops"] = cost
            record.update(predicted_transcript=text, normalized_prediction=normalized,
                          inference_time_ms=ms, real_time_factor=ms / 1000 / meta["duration_seconds"], **metrics)
        elif predict() != record["predicted_transcript"]:
            raise RuntimeError(f"Whisper prediction mismatch at {row['demand_id']}")
        yield index, predict


def prepare_base(rows):
    for row in rows:
        if row["benchmark_config"]["multilingual"]:
            raise ValueError("Base profiling requires the English reference dataset")
        tiny = row["models"]["tiny"]
        row["models"] = {"base": {"model": whisper.get_model_id("base"),
                                  "normalized_reference": tiny["normalized_reference"],
                                  "long_form": tiny["long_form"]}}


def replay(task, args, settings, meter, calibrate=None):
    from tqdm import tqdm

    source = Path("json_demands") / task / "demands.json"
    output = args.output_dir / task / "demands.json"
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate output directory to preserve the original demands")
    raw = source.read_bytes()
    rows = json.loads(raw)[:args.limit]
    config = dict(settings, source_sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows))
    local = settings.get("local_profile", False)
    if local and task == "whisper":
        for row in rows:
            row["benchmark_config"].update(torch_version=settings["torch"],
                                           transformers_version=settings["transformers"])
    sizes = yolo.MODEL_NAMES.values() if task == "yolo" else whisper.MODEL_SIZES
    if settings.get("base_only"):
        prepare_base(rows)
        sizes = ("base",)
    queries = yolo_queries if task == "yolo" else whisper_queries
    manifest = output.with_name("measurement.json")
    journal = output.with_name("progress.jsonl")
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"Source, limits or sensor settings changed. Choose a new output directory for {task}")
    elif output.exists() or journal.exists():
        raise ValueError(f"Unrecognized existing results in {output.parent}")
    else:
        whisper.atomic_write_json(manifest, config)

    with journal.open("a+b") as log:
        log.seek(0)
        while line := log.readline():
            if not line.endswith(b"\n"):
                log.truncate(log.tell() - len(line))
                break
            index, size, entry = json.loads(line)
            if local:
                rows[index]["models"][size] = entry
                continue
            energy = entry
            if "server_j" not in energy and "rapl_j" in energy:
                energy.update(component_summary(energy["gpu_j"], energy["rapl_j"]))
            rows[index]["models"][size]["energy"] = energy
        for size in sizes:
            remaining = sum("energy" not in row["models"][size] for row in rows)
            if not remaining:
                continue
            baseline = None
            stream = queries(rows, size, local=True) if local else queries(rows, size)
            for index, query in tqdm(stream, total=remaining, desc=f"{task}/{size}"):
                if calibrate and baseline is None:
                    baseline = calibrate()
                    tqdm.write(f"{task}/{size} idle power: {baseline}")
                energy = meter(query, baseline) if calibrate else meter(query)
                rows[index]["models"][size]["energy"] = energy
                entry = rows[index]["models"][size] if local else energy
                log.write((json.dumps([index, size, entry], allow_nan=False) + "\n").encode())
                log.flush()
            del query  # Release the previous model before loading the next one.
    if not rows or any("energy" not in row["models"][size] for row in rows for size in sizes):
        raise RuntimeError("Incomplete measurements")
    whisper.atomic_write_json(output, rows)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true", help="Profile Whisper Base.en separately using portable inputs")
    parser.add_argument("--local-profile", action="store_true",
                        help="Measure local latency and predictions using the portable inputs and weights")
    parser.add_argument("--check", action="store_true", help="Probe sensors only")
    parser.add_argument("--task", choices=["yolo", "whisper", "both"], default="both")
    parser.add_argument("--limit", type=int, help="Only measure the first N demands per task")
    parser.add_argument("--idle-seconds", type=float, default=10, help="Idle power sample per loaded model")
    parser.add_argument("--seconds", type=float, default=1.0, help="Minimum seconds per burst (at least 3 calls)")
    parser.add_argument("--output-dir", type=Path, default=Path("json_demands/energy"))
    args = parser.parse_args()
    if args.base_only:
        args.local_profile = True
        args.task = "whisper"
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.idle_seconds)) or (args.limit is not None and args.limit <= 0):
        parser.error("Use positive limits and a finite positive duration")

    import pynvml as nv
    import torch

    zones = rapl_zones()
    try:
        handle = check_sensors(zones, nv, torch)
        if args.check:
            return
        settings = {"gpu": nv.nvmlDeviceGetName(handle), "uuid": nv.nvmlDeviceGetUUID(handle),
                    "idle_seconds": args.idle_seconds, "settle_seconds": 5,
                    "rapl": list(zones), "minimum_seconds": args.seconds, "minimum_repetitions": 3}

        if args.base_only:
            settings["base_only"] = True
            settings["model"] = whisper.get_model_id("base")
            with Path("weights/base/model.safetensors").open("rb") as weights:
                settings["weights_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
            if args.output_dir == Path("json_demands/energy"):
                args.output_dir = Path("json_demands/base") / settings["uuid"]
        if args.local_profile:
            import platform
            from importlib.metadata import version
            cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")), platform.processor())
            try:
                limit = nv.nvmlDeviceGetPowerManagementLimit(handle)
            except nv.NVMLError_NotSupported:
                limit = None
            if not any("/package" in key for key in zones):
                raise SystemExit("Local profiles require CPU package energy for comparable totals")
            settings.update(local_profile=True, cpu=cpu, driver=nv.nvmlSystemGetDriverVersion(),
                            torch=str(torch.__version__), transformers=version("transformers"),
                            ultralytics=version("ultralytics"), power_limit_mw=limit)
            if args.output_dir == Path("json_demands/energy"):
                args.output_dir = Path("json_demands/hardware") / settings["uuid"]

        def gpu_mj():
            return nv.nvmlDeviceGetTotalEnergyConsumption(handle)

        def calibrate():
            return idle_power(torch.cuda.synchronize, gpu_mj, zones, args.idle_seconds)

        def meter(query, baseline):
            return measure(query, torch.cuda.synchronize, gpu_mj, zones, args.seconds, baseline)

        with torch.inference_mode():
            for task in (["yolo", "whisper"] if args.task == "both" else [args.task]):
                replay(task, args, settings, meter, calibrate)
    finally:
        try:
            nv.nvmlShutdown()
        except nv.NVMLError_Uninitialized:
            pass


if __name__ == "__main__":
    main()
