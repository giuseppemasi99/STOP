#!/usr/bin/env python3
"""
Residual bandwidth bottlenecks (Gbps) from Switzerland to selected countries, per 15-min traffic matrix step.

Output format (JSON)
--------------------
{
  "0": { "Italy": 12.34, "Germany": 8.91, ... },
  "1": { "Italy": 11.22, "Germany": 9.10, ... },
  ...
}

Where:
- outer key = timestep index as a string ("0", "1", ...)
- inner key = destination country (no "Switzerland" key)
- value = bottleneck residual bandwidth along the hop-shortest path, in Gbps

Dependencies:
  pip install networkx
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from glob import glob
from typing import Any, Dict, List, Tuple

import networkx as nx


# ----------------------------
# Topology parsing (GML-like)
# ----------------------------

def _parse_scalar(s: str) -> Any:
    s = s.strip()
    if not s:
        return ""
    if s.startswith('"'):
        return s.strip().strip('"')
    try:
        if any(c in s for c in (".", "e", "E")):
            return float(s)
        return int(s)
    except ValueError:
        return s


def parse_gml_nodes_edges(path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    stack: List[str] = []
    current: Dict[str, Any] | None = None

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            if line == "graph [":
                stack.append("graph")
                continue
            if line == "node [":
                stack.append("node")
                current = {}
                continue
            if line == "edge [":
                stack.append("edge")
                current = {}
                continue

            if line == "]":
                if not stack:
                    continue
                ended = stack.pop()
                if ended == "node" and current is not None:
                    nodes.append(current)
                    current = None
                elif ended == "edge" and current is not None:
                    edges.append(current)
                    current = None
                continue

            if not stack or stack[-1] not in ("node", "edge"):
                continue

            if " " not in line:
                continue

            key, rest = line.split(None, 1)
            if current is None:
                current = {}
            current[key] = _parse_scalar(rest)

    return nodes, edges


def build_capacity_graph(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> nx.Graph:
    """
    Undirected topology graph with edge attribute:
      capacity_bps: float
    """
    G = nx.Graph()

    for n in nodes:
        if "id" not in n:
            continue
        nid = int(n["id"])
        G.add_node(nid, **n)

    for e in edges:
        if "source" not in e or "target" not in e:
            continue
        u, v = int(e["source"]), int(e["target"])
        if u not in G or v not in G:
            continue

        if "LinkSpeedRaw" not in e:
            raise ValueError("Topology edge missing LinkSpeedRaw; cannot determine bandwidth.")
        cap = float(e["LinkSpeedRaw"])

        # If duplicates exist, keep maximum capacity
        if G.has_edge(u, v):
            G[u][v]["capacity_bps"] = max(float(G[u][v]["capacity_bps"]), cap)
        else:
            G.add_edge(u, v, capacity_bps=cap)

    return G


# ----------------------------
# Traffic-matrix parsing
# ----------------------------

def read_rates(path):
    """Read sparse TOTEM origin/destination rates. The duration is a bin width."""
    root = ET.parse(path).getroot()
    unit = root.find("./info/units/unit[@type='bandwidth']")
    factors = {"bps": 1, "kbps": 1000, "mbps": 1e6, "gbps": 1e9}
    factor = factors.get(unit.get("value", "").lower()) if unit is not None else None
    if not factor:
        raise ValueError(f"Unknown bandwidth unit in {path}")
    rates = {}
    for src in root.findall("./IntraTM/src"):
        for dst in src.findall("dst"):
            pair = int(src.attrib["id"]), int(dst.attrib["id"])
            rate = float(dst.text) * factor
            if pair in rates or rate < 0 or not math.isfinite(rate):
                raise ValueError(f"Invalid or duplicate rate {pair} in {path}")
            rates[pair] = rate
    if not rates:
        raise ValueError(f"No traffic rates in {path}")
    return rates


def distance_km(graph, path):
    """Sum great-circle distances along the chosen path."""
    total = 0.0
    for a, b in zip(path, path[1:]):
        lat, lon = (math.radians(graph.nodes[a][k]) for k in ("Latitude", "Longitude"))
        other, east = (math.radians(graph.nodes[b][k]) for k in ("Latitude", "Longitude"))
        h = math.sin((lat-other)/2)**2 + math.cos(lat)*math.cos(other)*math.sin((lon-east)/2)**2
        total += 12742 * math.asin(min(1, math.sqrt(h)))
    return total


def norm_country(s: str) -> str:
    return " ".join(s.strip().lower().split())


def country_to_node_id(G: nx.Graph) -> Dict[str, int]:
    m: Dict[str, int] = {}
    for nid, data in G.nodes(data=True):
        if "Country" in data and str(data["Country"]).strip():
            m[norm_country(str(data["Country"]))] = nid
    return m


def link_loads(rates, routes):
    # Full duplex: each direction has its own capacity.
    loads = {}
    for pair, rate in rates.items():
        path = routes[pair]
        for edge in zip(path, path[1:]):
            loads[edge] = loads.get(edge, 0.0) + rate
    return loads


def bottleneck_gbps(graph, path, loads):
    return min(graph[a][b]["capacity_bps"] - loads.get((a, b), 0.0)
               for a, b in zip(path, path[1:])) / 1e9


DEFAULT_TARGETS = [
    "Italy",
    "Germany",
    "France",
    "Spain",
    "United Kingdom",
    "Austria",
    "Netherlands",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True, help="Path to geant_gml.txt")
    ap.add_argument("--tm-glob", required=True, help='Glob for TM files, e.g. "IntraTM-*.xml"')
    ap.add_argument("--n-steps", type=int, default=None, help="Process only first n files after sorting.")
    ap.add_argument("--src-country", default="Switzerland", help="Default: Switzerland")
    ap.add_argument("--dst-countries", nargs="*", default=DEFAULT_TARGETS)
    ap.add_argument("--mapping", required=True, help="Scenario JSON mapping anonymous IDs to countries")
    ap.add_argument("--out", default="geant_residuals.json", help="JSON output path")
    ap.add_argument("--indent", type=int, default=2, help="JSON indent level (default 2)")
    args = ap.parse_args()

    # Topology
    nodes, edges = parse_gml_nodes_edges(args.topology)
    G = build_capacity_graph(nodes, edges)


    # Country -> node id mapping
    c2id = country_to_node_id(G)
    src_key = norm_country(args.src_country)
    if src_key not in c2id:
        raise SystemExit(f"Source country not found in topology Country fields: {args.src_country}")
    src_id = c2id[src_key]

    dst_list: List[Tuple[str, int]] = []
    for c in args.dst_countries:
        k = norm_country(c)
        if k not in c2id:
            raise SystemExit(f"Destination country not found in topology Country fields: {c}")
        dst_list.append((c, c2id[k]))

    # TM files
    tm_files = sorted(glob(args.tm_glob))
    if not tm_files:
        raise SystemExit(f"No traffic matrix files matched: {args.tm_glob}")
    if args.n_steps is not None:
        tm_files = tm_files[: args.n_steps]

    scenario = json.loads(Path(args.mapping).read_text())
    mapping = {int(i): c2id[norm_country(country)] for i, country in scenario["router_countries"].items()}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate country in router mapping")
    routes = {(i, j): nx.shortest_path(G, a, b)
              for i, a in mapping.items() for j, b in mapping.items()}
    paths = {country: nx.shortest_path(G, src_id, node) for country, node in dst_list}
    results = {}
    for step, tm_path in enumerate(tm_files):
        rates = read_rates(tm_path)
        loads = link_loads(rates, routes)
        values = {country: bottleneck_gbps(G, path, loads) for country, path in paths.items()}
        if min(values.values()) <= 0:
            raise ValueError(f"Route saturated at step {step}: {values}")
        results[str(step)] = values

    metadata = {}
    for country, path in paths.items():
        metadata[country] = {
            "path": [G.nodes[node]["Country"] for node in path],
            "distance_km": round(distance_km(G, path), 3),
            "ci_g_per_kwh": scenario["ci_g_per_kwh"][country],
        }
    Path(args.out).with_suffix(".sites.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    # Write JSON
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=args.indent, sort_keys=True)

    print(f"Wrote {len(results)} steps to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())