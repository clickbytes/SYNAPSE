import unittest

from benchmarks.energy_reference_analysis import difference_cumulative_energy_mj, integrate_instantaneous_power


class TestEnergyReferenceAnalysis(unittest.TestCase):
    def test_exact_cumulative_difference_and_zero_observed_difference(self):
        maximum = 2**64 - 1
        self.assertEqual(difference_cumulative_energy_mj(maximum - 7, maximum, same_counter_epoch=True),
                         {"status": "complete", "counter_delta_millijoules": 7, "reason": None})
        self.assertEqual(difference_cumulative_energy_mj(maximum, maximum, same_counter_epoch=True)
                         ["counter_delta_millijoules"], 0)

    def test_missing_or_changed_epoch_and_invalid_counter(self):
        for before, after, shared_epoch, expected_status in (
            (None, 1, True, "incomplete"), (1, None, True, "incomplete"),
            (1, 2, None, "incomplete"), (1, 2, False, "invalid"), (2, 1, True, "invalid"),
            (0, 2**64, True, "invalid"), (-1, 1, True, "invalid"), (0, True, True, "invalid"),
            (0, 1, 1, "invalid"),
        ):
            with self.subTest(before=before, after=after, shared_epoch=shared_epoch):
                result = difference_cumulative_energy_mj(before, after, same_counter_epoch=shared_epoch)
                self.assertEqual(result["status"], expected_status)
                self.assertIsNone(result["counter_delta_millijoules"])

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
