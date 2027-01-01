import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import measure_energy as energy


class EnergyTests(unittest.TestCase):
    def test_components_and_wrap(self):
        package = Mock()
        core = Mock()
        package.read_text.side_effect = ["9000000", "5000000"]
        core.read_text.side_effect = ["0", "3000000"]
        zones = {"package": (package, 10000000), "core": (core, 10000000)}
        query, sync = Mock(), Mock()
        with patch.object(energy.time, "perf_counter", side_effect=[0, 1.2, 1.2]):
            result = energy.measure(query, sync, Mock(side_effect=[1000, 13000]), zones, 1)
        self.assertEqual(result, {"repetitions": 3, "window_s": 1.2,
                                  "gpu_j": 4, "rapl_j": {"package": 2, "core": 1},
                                  "cpu_package_j": 2, "cpu_cores_j": 1, "ram_j": None,
                                  "server_j": None, "measured_components_sum_j": 6})
        self.assertEqual(query.call_count, 3)
        self.assertEqual(sync.call_count, 4)

    def test_unchanged_auxiliary_counters(self):
        zones = {}
        for domain in ("package-0", "core", "uncore", "psys"):
            path = Mock()
            path.read_text.side_effect = ["0", "3000000" if domain in ("package-0", "core") else "0"]
            zones["zone/" + domain] = (path, 10000000)
        with patch.object(energy.time, "perf_counter", side_effect=[0, 1, 1]):
            result = energy.measure(Mock(), Mock(), Mock(side_effect=[0, 6000]), zones, 1)
        self.assertEqual(result["rapl_j"]["zone/uncore"], 0)
        self.assertEqual(result["rapl_j"]["zone/psys"], 0)
        self.assertEqual(result["measured_components_sum_j"], 3)
        self.assertIsNone(result["server_j"])

    def test_stalled_cpu_package_still_fails(self):
        path = Mock()
        path.read_text.return_value = "123"
        with self.assertRaisesRegex(RuntimeError, "package-0"):
            energy.counter_window(Mock(), Mock(), Mock(side_effect=[0, 500]),
                                  {"intel-rapl:0/package-0": (path, 10000000)})

    def test_idle_and_incremental(self):
        path = Mock()
        path.read_text.side_effect = ["0", "8000000", "8000000", "11000000"]
        zones = {"package": (path, 20000000)}
        gpu = Mock(side_effect=[0, 4000, 4000, 16000])
        with patch.object(energy.time, "sleep"), patch.object(
                energy.time, "perf_counter", side_effect=[0, 2, 10, 11.5, 11.5]):
            idle = energy.idle_power(Mock(), gpu, zones, 2)
            result = energy.measure(Mock(), Mock(), gpu, zones, 1, idle)
        self.assertEqual(idle, {"window_s": 2, "gpu_w": 2, "rapl_w": {"package": 4}})
        self.assertEqual(result["measured_components_sum_j"], 5)
        net = result["incremental"]
        self.assertEqual(net["gpu_j"], 3)
        self.assertEqual(net["cpu_package_j"], -1)
        self.assertEqual(net["measured_components_sum_j"], 2)
        self.assertIsNone(net["server_j"])
        self.assertIsNone(net["ram_j"])

    def test_multiple_packages_and_dram(self):
        result = energy.component_summary(4, {"intel-rapl:0/package-0": 2,
                                              "intel-rapl:1/package-1": 3,
                                              "intel-rapl:0:0/core": 1,
                                              "intel-rapl:0:1/dram": .5,
                                              "intel-rapl:2/psys": 12})
        self.assertEqual(result["cpu_package_j"], 5)
        self.assertEqual(result["ram_j"], .5)
        self.assertEqual(result["measured_components_sum_j"], 9.5)
        self.assertIsNone(result["server_j"])

    def test_short_queries_and_stalled_gpu(self):
        query = Mock()
        with patch.object(energy.time, "perf_counter", side_effect=[0, .75, 1, 1]):
            with self.assertRaisesRegex(RuntimeError, "NVML"):
                energy.measure(query, Mock(), lambda: 5, {}, 1)
        self.assertEqual(query.call_count, 4)

    def test_resume_and_preserve_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(limit=1, output_dir=Path(temp))
            path = Path(temp) / "yolo"
            def queries(rows, size):
                if "energy" not in rows[0]["models"][size]:
                    yield 0, lambda: None

            with patch.object(energy, "yolo_queries", queries):
                with self.assertRaises(InterruptedError):
                    energy.replay("yolo", args, {}, Mock(side_effect=[{"gpu_j": 1}, InterruptedError]))
                self.assertFalse((path / "demands.json").exists())
                with (path / "progress.jsonl").open("ab") as log:
                    log.write(b"[0,")
                energy.replay("yolo", args, {}, Mock(side_effect=[{"gpu_j": 2}, {"gpu_j": 3}]))
                with self.assertRaises(ValueError):
                    energy.replay("yolo", args, {"uuid": "different"}, Mock())
            row = json.loads((path / "demands.json").read_text())[0]
            self.assertEqual([row["models"][k].pop("energy")["gpu_j"]
                              for k in ("nano", "medium", "large")], [1, 2, 3])
            self.assertEqual(row, json.loads(Path("json_demands/yolo/demands.json").read_text())[0])

    def test_base_only_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(limit=1, output_dir=Path(temp))
            settings = dict(local_profile=True, base_only=True, torch="test", transformers="test")
            def queries(rows, size, local):
                self.assertTrue(local)
                self.assertEqual(size, "base")
                self.assertEqual(list(rows[0]["models"]), ["base"])
                record = rows[0]["models"]["base"]
                self.assertEqual(record["model"], "openai/whisper-base.en")
                self.assertNotIn("predicted_transcript", record)
                self.assertNotIn("gflops", record)
                record.update(predicted_transcript="test", gflops=100.)
                yield 0, lambda: None

            meter = Mock(return_value={"gpu_j": 1})
            with patch.object(energy, "whisper_queries", queries):
                energy.replay("whisper", args, settings, meter)
                energy.replay("whisper", args, settings, meter)
            meter.assert_called_once()
            row = json.loads((Path(temp)/"whisper/demands.json").read_text())[0]
            self.assertEqual(row["models"]["base"]["gflops"], 100.)
            self.assertEqual(row["models"]["base"]["energy"]["gpu_j"], 1)
