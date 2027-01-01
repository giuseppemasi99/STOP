"""Black-box regression for information available before STOP dispatch."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("STOP_BINARY", ROOT / "build-sweep/STOP")).resolve()


@unittest.skipUnless(BINARY.is_file(), "Build STOP or set STOP_BINARY")
class DispatchTest(unittest.TestCase):
    def test_outcomes_are_feedback_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {"reference": "a", "machines": ["a"], "profiles": {"a": "a"},
                    "dispatcher": {"a": {"gflops_per_second": 1000, "power_w": 100}}}
            path = root / "profiles.json"
            path.write_text(json.dumps(spec))
            inputs = root / "a/yolo/demands.json"
            inputs.parent.mkdir(parents=True)

            def run(label, gflops, seconds, joules, correct):
                model = dict(gflops=gflops, correct=correct, energy=dict(
                    repetitions=3, window_s=seconds*3, measured_components_sum_j=joules))
                row = dict(image="img", input_bytes=1234, width=500, height=500,
                           ground_truth_label="cat", models=dict.fromkeys(["nano","medium","large"], model))
                inputs.write_text(json.dumps([row]))
                out = root / label
                subprocess.run([str(BINARY), "--hardware_profiles", str(path), "--model_name", "Yolo",
                                "--method", "STOP", "--V", "5", "--seed", "17", "--n_machines", "1",
                                "--max_demands_per_round", "11", "--execution", "gross",
                                "--C_avg", "0.001", "--R_avg", "1", "--output_dir", str(out)],
                               cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
                config = json.loads((out/"config.json").read_bytes())
                steps = []
                for i in range(300):
                    step = json.loads((out/f"t={i}.json").read_bytes())
                    del step["elapsed_time"]
                    steps.append(step)
                return config, steps

            cfg, first = run("first", 1, .2, 1, True)
            self.assertEqual(cfg["delta_j_original"], [85,90,95])
            self.assertEqual(cfg["P_avg_original"], 90)
            self.assertEqual((cfg,first), run("changed_flops", 5000, .2, 1, True))
            other_cfg, other = run("changed_outcomes", 1, .4, 1000, False)
            self.assertEqual(cfg, other_cfg)
            self.assertEqual(first[0]["assignments"], other[0]["assignments"])
            for key in ("Q_k", "W_k", "Z_k", "Y"):
                self.assertNotEqual(first[0][key], other[0][key])
