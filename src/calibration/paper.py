"""Figure 1–4 settings for the measured STOP replay."""
import json


def scenarios():
    # Figure order, inclusive A_max, gCO2e/s, seconds, percent.
    for model, regime, maximum, carbon, response, score in [
        ("Yolo", "low", 1000, .001, 2, 90),
        ("Whisper", "low", 100, .004, .2, 94),
        ("Yolo", "high", 3000, .003, 7, 90),
        ("Whisper", "high", 1000, .025, 2, 94),
    ]:
        yield dict(model=model, regime=regime, min_arrivals=10, max_arrivals=maximum,
                   C_avg=carbon, R_avg=response, P_avg=score)


def combine(rows, base):
    index = {r["demand_id"]: r for r in base}
    if len(index) != len(base) or len(index) != len(rows):
        raise ValueError("Missing or duplicate Base records")
    for row in rows:
        other = index.pop(row["demand_id"])
        if any(row[key] != other[key] for key in ("audio_sha256", "input_bytes",
                                                  "ground_truth_transcript", "duration_seconds")):
            raise ValueError(f"Different audio for {row['demand_id']}")
        models = row["models"]
        selected = dict(tiny=models["tiny"], base=other["models"]["base"], small=models["small"])
        for size, data in selected.items():
            if data["model"] != f"openai/whisper-{size}.en":
                raise ValueError(f"Unexpected checkpoint for {size}")
        yield dict(row, models=selected)


def prepare(hardware, output):
    """Build derived profiles inside this run, preserving all source data."""
    for uuid in json.loads((hardware/"profiles.json").read_text())["profiles"].values():
        original = hardware/uuid
        extra = hardware.parent/"base"/uuid
        for folder in (original, extra):
            manifest = json.loads((folder/"whisper/measurement.json").read_bytes())
            if manifest["uuid"] != uuid:
                raise ValueError(f"GPU mismatch in {folder}")
        target = output/uuid
        (target/"whisper").mkdir(parents=True)
        (target/"yolo").symlink_to((original/"yolo").resolve(), target_is_directory=True)
        rows, base = [json.loads((p/"whisper/demands.json").read_bytes()) for p in (original, extra)]
        with (target/"whisper/demands.json").open("w") as stream:
            json.dump(list(combine(rows, base)), stream, allow_nan=False)
