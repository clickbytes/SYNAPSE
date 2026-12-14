import unittest

from benchmarks.plan_repeatability import plan_repeatability
from benchmarks.summarize_repeatability import summarize_repeatability
from tests.test_repeatability_plan import paired_manifest


class TestRepeatabilitySummary(unittest.TestCase):
    def test_partial_pairs_are_not_converted_to_zero(self):
        plan = plan_repeatability(paired_manifest(), 2)
        first = plan["blocks"][0]["pairs"][0]
        data = {row["invocation_id"]: 10 if row["backend"] == "cpu" else 30
                for row in first["invocations"]}
        report = summarize_repeatability(plan, data, minimum_complete_blocks=2)
        self.assertEqual(report["scientific_acceptance"], "unverified")
        cell = next(cell for cell in report["cells"] if cell["cell"] == first["cell"])
        self.assertEqual(cell["status"], "incomplete")
        self.assertEqual(cell["complete_pairs"], 1)
        self.assertEqual(cell["planned_pairs"], 2)
        self.assertEqual(cell["median_cuda_cpu_ratio"], 3)
        self.assertEqual(sum(pair["status"] == "incomplete" for pair in report["pairs"]), 3)

    def test_large_finite_ratios_have_finite_median(self):
        plan = plan_repeatability(paired_manifest(), 2)
        data = {row["invocation_id"]: 1e308 if row["backend"] == "cuda" else 1
                for block in plan["blocks"] for pair in block["pairs"] for row in pair["invocations"]}
        report = summarize_repeatability(plan, data, minimum_complete_blocks=2)
        self.assertTrue(all(cell["median_cuda_cpu_ratio"] == 1e308 for cell in report["cells"]))

    def test_unregistered_or_nonfinite_rates_are_rejected(self):
        plan = plan_repeatability(paired_manifest(), 2)
        identifier = plan["blocks"][0]["pairs"][0]["invocations"][0]["invocation_id"]
        for data in ({"other": 1}, {identifier: float("inf")}, {identifier: 0}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                summarize_repeatability(plan, data, minimum_complete_blocks=2)
