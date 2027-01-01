"""Collect completed Whisper Base runs via interactive SCP, without replacing existing data."""
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from src.whisper.save_json import validate_record

ROOT = Path(__file__).resolve().parent / "json_demands"
BASE = ROOT / "base"
HOSTS = {
    "2060": os.getenv("STOP_2060_HOST") or "Desktop-JPM",
    "3070": os.getenv("STOP_3070_HOST") or "Alien-1",
}
PROFILES = json.loads((ROOT / "hardware/profiles.json").read_bytes())["profiles"]
SOURCE = (ROOT / "whisper/demands.json").read_bytes()
REFERENCE = json.loads(SOURCE)
LOCAL = BASE / PROFILES["3080"] / "whisper"
WEIGHTS = json.loads((LOCAL / "measurement.json").read_bytes())["weights_sha256"]


def verify(folder, uuid):
    cfg = json.loads((folder / "measurement.json").read_bytes())
    if (cfg["uuid"] != uuid or cfg["model"] != "openai/whisper-base.en"
            or cfg["weights_sha256"] != WEIGHTS
            or cfg["source_sha256"] != hashlib.sha256(SOURCE).hexdigest()):
        raise ValueError("Unexpected GPU, model, weights or reference data")
    rows = json.loads((folder / "demands.json").read_bytes())
    if not len(rows) == cfg["rows"] == len(REFERENCE) == 2703:
        raise ValueError(f"Expected 2703 clips, found {len(rows)}")
    records = []
    for i, (row, ref) in enumerate(zip(rows, REFERENCE)):
        if any(row[k] != ref[k] for k in ("demand_id", "audio_sha256", "ground_truth_transcript")):
            raise ValueError(f"Reference mismatch at clip {i}")
        x = row["models"]["base"]
        validate_record(row | x)
        e = x["energy"]
        if (x["model"] != cfg["model"] or e["repetitions"] < 3 or e["window_s"] < 1
                or x["normalized_reference"] != ref["models"]["tiny"]["normalized_reference"]):
            raise ValueError(f"Invalid Base measurement at clip {i}")
        for energy in (e, e["incremental"]):
            total = energy["measured_components_sum_j"]
            if not math.isclose(total, energy["gpu_j"] + energy["cpu_package_j"]):
                raise ValueError(f"Energy component mismatch at clip {i}")
        values = (1000*e["window_s"]/e["repetitions"], e["measured_components_sum_j"],
                  e["incremental"]["measured_components_sum_j"], x["inference_time_ms"])
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"Invalid time or energy at clip {i}")
        records.append((*values[:3], x["performance"]))
    ms, gross, net, score = map(mean, zip(*records))
    print(f"{cfg['gpu']} | {len(rows)} clips | {ms:.2f} ms | gross {gross:.2f} J | "
          f"incremental {net:.2f} J | score {score:.2f}%", flush=True)


def collect(gpu, host):
    uuid = PROFILES[gpu]
    dest = BASE / uuid / "whisper"
    if dest.exists():
        print(f"Checking existing {dest}")
        verify(dest, uuid)
        return
    remote = f"{host}:Projects/portable-stop/whisper-base/json_demands/base/{uuid}/whisper"
    print(f"Collecting RTX {gpu} from {host}", flush=True)
    with TemporaryDirectory(dir=BASE) as tmp:
        stage = Path(tmp) / "whisper"
        stage.mkdir()
        subprocess.run(["scp", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
                        remote + "/*.json", str(stage)], check=True)
        verify(stage, uuid)
        dest.parent.mkdir(exist_ok=True)
        stage.rename(dest)
        print(f"Saved {dest}")


if __name__ == "__main__":
    verify(LOCAL, PROFILES["3080"])
    failed = False
    for gpu, host in HOSTS.items():
        try:
            collect(gpu, host)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            print(f"RTX {gpu} collection failed: {exc}")
            failed = True
    raise SystemExit(int(failed))
