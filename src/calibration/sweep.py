"""Generate and run paired STOP calibration scenarios from the empirical profiles."""
import argparse
import csv
import json
import random
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARDWARE = ROOT / "json_demands/hardware"
SITES = ROOT / "geant_residuals.sites.json"
TRACE = ROOT / "geant_residuals.json"
FLEETS = range(3, 8)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def scenarios():
    """Reuse the approved pilot loads without deriving parameters from replay outcomes."""
    yield from read(ROOT / "experiments/calibration/scenarios.json")


def placement(rep, seed, profile_root=HARDWARE):
    countries = sorted(read(SITES))
    random.Random(seed).shuffle(countries)
    profiles = read(HARDWARE / "profiles.json")
    order = profiles["machines"]
    offset = rep % len(order)
    profiles["machines"] = order[offset:] + order[:offset]
    profiles["profiles"] = {key: str(profile_root / val) for key, val in profiles["profiles"].items()}
    return countries, profiles


def run(job):
    binary, base, scenario, seed, k, v, mode, weighting = job
    label = scenario["model"] + "-" + scenario["regime"]
    folder = base / f"seed-{seed}" / label / mode / f"V-{v}" / f"K-{k}"
    folder.mkdir(parents=True, exist_ok=True)
    layout = base / f"seed-{seed}"
    options = dict(method="STOP", model_name=scenario["model"], seed=seed, n_machines=k, V=v,
                   C_avg=scenario["C_avg"], R_avg=scenario["R_avg"], execution=mode,
                   performance_weighting=weighting,
                   min_demands_per_round=scenario["min_arrivals"],
                   max_demands_per_round=scenario["max_arrivals"]+1,
                   hardware_profiles=layout / "profiles.json", country_order_json=layout / "countries.json",
                   residuals_json=TRACE, sites_json=SITES, output_dir=folder)
    if "P_avg" in scenario:
        options["P_avg"] = scenario["P_avg"]
        if scenario["model"] == "Whisper":
            options["model_name"] = "WhisperPaper"
    command = [str(binary)]
    for key, value in options.items():
        command.extend(["--"+key, str(value)])
    with (folder / "run.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    config = read(folder / "config.json")
    if "P_avg" in scenario and (config["P_avg_original"] != scenario["P_avg"]
                                or config["model_name"] != options["model_name"]):
        raise ValueError(f"Incorrect paper settings in {folder}")
    if config.get("performance_weighting", "arrival") != weighting:
        raise ValueError(f"Incorrect performance weighting in {folder}")
    if config["country_k"] != read(layout / "countries.json")[:k]:
        raise ValueError(f"Incorrect country order in {folder}")
    rounds = [read(folder / f"t={i}.json") for i in range(300)]
    arrivals = sum(r["arrivals"] for r in rounds)
    served = sum(sum(r["throughput"]) for r in rounds)
    if any(sum(r["throughput"]) > r["arrivals"] or r["t"] != i for i,r in enumerate(rounds)):
        raise ValueError(f"Invalid round in {folder}")
    score = sum((r["performance"] or 0)*sum(r["throughput"]) for r in rounds) / served
    def worst(key):
        return max(statistics.mean(r[key][i] for r in rounds) for i in range(k))
    carbon, delay = worst("emission_k"), worst("response_time_k")
    return dict(scenario=label, mode=mode, seed=seed, K=k, V=v, arrivals=arrivals, served=served,
                acceptance_pct=100*served/arrivals, score=score, target=config["P_avg_original"],
                C_avg=scenario["C_avg"], R_avg=scenario["R_avg"],
                worst_mean_carbon=carbon, worst_mean_delay=delay,
                carbon_ok=carbon<=scenario["C_avg"], delay_ok=delay<=scenario["R_avg"],
                performance_ok=score>=config["P_avg_original"],
                max_final_backlog_s=max(q/f for q,f in zip(rounds[-1]["Q_k"],config["FLOPS_k"])),
                max_solver_s=max(r["elapsed_time"] for r in rounds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT/"build-sweep/STOP")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 18, 19])
    parser.add_argument("--values", nargs="+", type=int, default=[25, 250, 2500])
    parser.add_argument("--modes", nargs="+", choices=["gross","incremental"], default=["gross"])
    parser.add_argument("--performance-weighting", choices=["arrival", "served"], default="arrival")
    parser.add_argument("--paper", action="store_true", help="Use Figure 1–4 budgets, arrivals and model sizes")
    args = parser.parse_args()
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=False)
    profile_root = HARDWARE
    if args.paper:
        import paper
        profile_root = base/"profiles"
        paper.prepare(HARDWARE, profile_root)
        cases = list(paper.scenarios())
    else:
        cases = list(scenarios())
    save(base/"scenarios.json", cases)
    for rep,seed in enumerate(args.seeds):
        countries, profiles = placement(rep, seed, profile_root)
        folder = base / f"seed-{seed}"
        folder.mkdir()
        save(folder/"countries.json", countries)
        save(folder/"profiles.json", profiles)
    jobs = list(product([args.binary.resolve()], [base], cases, args.seeds, FLEETS, args.values, args.modes, [args.performance_weighting]))
    with ThreadPoolExecutor(args.jobs) as pool, (base/"runs.csv").open("w") as stream:
        for i,row in enumerate(pool.map(run, jobs)):
            if not i:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if (i+1)%10 == 0:
                print(i+1, "/", len(jobs), flush=True)


if __name__ == "__main__":
    main()
