import json
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from src.geant_scripts.dynamic_bandwidth_residual import (
    bottleneck_gbps, distance_km, link_loads, read_rates,
)


class NetworkTests(unittest.TestCase):
    def test_sparse_xml_and_units(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tm.xml"
            path.write_text("""<TrafficMatrixFile>
                <info><duration>900</duration><units><unit type="bandwidth" value="kbps"/></units></info>
                <IntraTM ASID="20965"><src id="17"><dst id="2">1500</dst></src>
                <src id="2"><dst id="17">23</dst></src></IntraTM></TrafficMatrixFile>""")
            self.assertEqual(read_rates(path), {(17, 2): 1500000, (2, 17): 23000})
            path.write_text(path.read_text().replace("kbps", "unknown"))
            with self.assertRaises(ValueError):
                read_rates(path)

    def test_path(self):
        graph = nx.path_graph(3)
        for node in graph:
            graph.nodes[node].update(Latitude=0, Longitude=node)
        nx.set_edge_attributes(graph, 1e9, "capacity_bps")
        paths = {(1, 2): [0, 1, 2], (2, 1): [2, 1, 0], (3, 2): [1, 2]}
        loads = link_loads({(1, 2): 1e8, (2, 1): 5e8, (3, 2): 2e8}, paths)
        self.assertAlmostEqual(bottleneck_gbps(graph, paths[1, 2], loads), .7)
        self.assertAlmostEqual(distance_km(graph, paths[1, 2]), 222.39, places=2)

    def test_site_coverage(self):
        root = Path(__file__).resolve().parents[1]
        trace = json.loads((root / "geant_residuals.json").read_text())
        sites = json.loads((root / "geant_residuals.sites.json").read_text())
        self.assertEqual(len(sites), 7)
        for t in range(300):
            self.assertEqual(set(trace[str(t)]), set(sites))
        for country, site in sites.items():
            self.assertEqual(site["path"][0], "Switzerland")
            self.assertEqual(site["path"][-1], country)
            rates = [row[country] for row in trace.values()]
            self.assertGreater(min(rates), 0)
            self.assertGreater(max(rates) - min(rates), .01)
