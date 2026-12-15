"""Synthetic tests only. No timing, GPU or model required."""
import math
import unittest

import synapse


class TestSynapseBootstrap(unittest.TestCase):
    def test_packed_weight_bound(self):
        r = synapse.estimate(32, 4, 256, 0.7)
        self.assertEqual(r["weight_gb_decimal"], 16)
        self.assertTrue(math.isclose(r["memory_only_tokens_per_second_upper_bound"], 11.2))
        self.assertTrue(r["not_a_hardware_measurement"])

    def test_invalid_inputs(self):
        for args in [(0, 4, 256, 1), (32, 0, 256, 1), (32, 4, -1, 1), (32, 4, 256, 1.1),
                     (32, 4, 256, float("nan")), (True, 4, 256, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                synapse.estimate(*args)

    def test_handles_intermediate_overflow_with_representable_results(self):
        result = synapse.estimate(1e308, 4, 1e308, 1)
        self.assertEqual(result["weight_gb_decimal"], 5e307)
        self.assertEqual(result["memory_only_tokens_per_second_upper_bound"], 2)

    def test_rejects_unrepresentable_final_values(self):
        for args in ((1e-300, 1e-300, 1, 1), (1e300, 1e300, 1, 1),
                     (1e-300, 8, 1e300, 1), (1e300, 8, 1e-300, 1)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "representable"):
                synapse.estimate(*args)

    def test_smoke_is_synthetic(self):
        result = synapse.smoke()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["evidence_class"], "synthetic")
        self.assertFalse(result["hardware_benchmark"])
