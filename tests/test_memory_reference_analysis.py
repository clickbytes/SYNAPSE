import unittest

from benchmarks.memory_reference_analysis import bandwidth, dependent_latency


class TestMemoryReferenceAnalysis(unittest.TestCase):
    def test_missing_and_invalid_are_distinct(self):
        self.assertEqual(bandwidth(1, 0, None)["status"], "missing")
        for duration in (0, -1, float("inf"), True):
            with self.subTest(duration=duration):
                self.assertEqual(bandwidth(1, 0, duration)["status"], "invalid")
        self.assertEqual(dependent_latency(None, 1)["status"], "missing")
        self.assertEqual(dependent_latency(1.5, 1)["status"], "invalid")

    def test_streaming_and_dependent_values_can_be_computed(self):
        report = bandwidth(800_000_000, 200_000_000, 0.5)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["combined_gb_per_second"], 2)
        self.assertAlmostEqual(dependent_latency(100, 1e-6)["nanoseconds_per_hop"], 10)
