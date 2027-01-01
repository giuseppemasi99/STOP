import unittest
from src.calibration.sweep import placement, scenarios
from src.calibration.summarize import summarize


class SweepTests(unittest.TestCase):
    def test_scenarios(self):
        cases = list(scenarios())
        self.assertEqual(len(cases), 4)
        for case in cases:
            self.assertEqual(case["min_arrivals"], 10)
            self.assertGreater(case["max_arrivals"], 10)
            self.assertEqual(case["regime"] == "low", case["expected_load"] < 1)
            self.assertGreater(case["C_avg"], 0)
            self.assertGreater(case["R_avg"], 0)

    def test_balanced_rotation(self):
        orders = []
        for rep in range(3):
            countries, config = placement(rep, 17+rep)
            self.assertEqual(len(set(countries)), 7)
            orders.append(config["machines"])
        for position in range(7):
            self.assertEqual({order[position%3] for order in orders}, {"2060", "3070", "3080"})

    def test_mismatched_comparisons(self):
        row = dict(scenario="Yolo-low", mode="gross", seed="17", K="3", V="25",
                   C_avg="1", R_avg="1", target="78", arrivals="500")
        for changed in [row, dict(row, K="4", arrivals="501"), dict(row, V="250", C_avg="2")]:
            with self.assertRaises(ValueError):
                list(summarize([row, changed]))

    def test_paper_settings(self):
        from src.calibration.paper import scenarios
        self.assertEqual([(r["max_arrivals"], r["C_avg"], r["R_avg"], r["P_avg"])
                          for r in scenarios()], [(1000, .001, 2, 90), (100, .004, .2, 94),
                                                 (3000, .003, 7, 90), (1000, .025, 2, 94)])

    def test_paper_base_join(self):
        from src.calibration.paper import combine
        def row(i, sizes):
            return dict(demand_id=str(i), audio_sha256=str(i), input_bytes=10,
                        duration_seconds=1, ground_truth_transcript="hello",
                        models={s: dict(model=f"openai/whisper-{s}.en", index=i) for s in sizes})
        old = [row(i, ["tiny", "small", "medium", "large"]) for i in [1, 2]]
        base = [row(i, ["base"]) for i in [2, 1]]
        models = list(combine(old, base))[0]["models"]
        self.assertEqual(list(models), ["tiny", "base", "small"])
        self.assertEqual(models["base"]["index"], 1)
        base[0]["audio_sha256"] = "changed"
        with self.assertRaises(ValueError):
            list(combine(old, base))
