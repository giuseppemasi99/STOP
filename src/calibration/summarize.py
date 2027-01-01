"""Combine paired calibration runs and report acceptance and constraint checks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows):
    groups = defaultdict(list)
    paired = {}
    seen = set()
    for r in rows:
        key = r["scenario"], r["mode"], int(r["V"]), int(r["K"])
        if (*key, r["seed"]) in seen:
            raise ValueError(f"Duplicate run {key}")
        seen.add((*key, r["seed"]))
        for label, fields in [(r["scenario"], ("C_avg", "R_avg", "target")),
                              ((r["scenario"], r["seed"]), ("arrivals",))]:
            values = tuple(r[k] for k in fields)
            if paired.setdefault(label, values) != values:
                raise ValueError(f"Unpaired budget or arrival count for {label}")
        groups[key].append(r)
    for (scenario, mode, v, k), group in sorted(groups.items()):
        def avg(field):
            return round(mean(float(r[field]) for r in group), 5)
        checks = ["carbon_ok", "delay_ok", "performance_ok"]
        yield dict(scenario=scenario, mode=mode, V=v, K=k, runs=len(group),
                   acceptance_pct=avg("acceptance_pct"), score=avg("score"),
                   carbon_g=avg("worst_mean_carbon"), response_s=avg("worst_mean_delay"),
                   mean_max_final_backlog_s=avg("max_final_backlog_s"),
                   **{field: sum(r[field]=="True" for r in group) for field in checks},
                   all_ok=sum(all(r[f]=="True" for f in checks) for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    summary = list(summarize(rows))
    with args.out.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
