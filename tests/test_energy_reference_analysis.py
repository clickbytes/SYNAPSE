import unittest

from benchmarks.energy_reference_analysis import integrate_instantaneous_power


class TestEnergyReferenceAnalysis(unittest.TestCase):
    def test_interpolates_both_bracketed_boundaries(self):
        result = integrate_instantaneous_power(-0.5, 0.5, [(-1, 10), (1, 30)], 2)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["covered_seconds"], 1)
        self.assertEqual(result["energy_joules"], 20)
        self.assertEqual(result["uncertainty"], "unquantified")

    def test_preserves_real_zero_and_irrelevant_missing_reading(self):
        result = integrate_instantaneous_power(1, 2, [(0, None), (1, 0), (2, 0)], 1)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["energy_joules"], 0)

    def test_never_bridges_missing_reading_or_excessive_gap(self):
        cases = [([(0, 5), (1, 5), (2, None), (3, 5), (4, 5)], 1.5, 2),
                 ([(0, 5), (1, 5), (3, 5), (4, 5)], 1.5, 2),
                 ([(1, 5), (2, 5), (3, 5)], 1.5, 2),
                 ([(0, 5), (1, 5), (2, 5)], 1.5, 2),
                 ([(1, 5)], 1.5, 0)]
        for samples, max_gap, expected_coverage in cases:
            with self.subTest(samples=samples):
                result = integrate_instantaneous_power(0, 4, samples, max_gap)
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["covered_seconds"], expected_coverage)
                self.assertIsNone(result["energy_joules"])

    def test_rejects_bad_order_and_nonphysical_values(self):
        for samples in ([(0, 5), (0, 5)], [(1, 5), (0, 5)], [(0, True), (1, 2)],
                        [(0, float("nan")), (1, 2)], [(0, -1), (1, 2)]):
            with self.subTest(samples=samples):
                result = integrate_instantaneous_power(0, 1, samples, 1)
                self.assertEqual(result["status"], "invalid")
                self.assertIsNone(result["energy_joules"])

    def test_unrepresentably_large_energy_is_invalid(self):
        result = integrate_instantaneous_power(0, 4, [(0, 1e308), (4, 1e308)], 4)
        self.assertEqual(result["status"], "invalid")
        self.assertIsNone(result["energy_joules"])
