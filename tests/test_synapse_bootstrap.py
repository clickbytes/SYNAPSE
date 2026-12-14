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
        for args in [(0, 4, 256, 1), (32, 0, 256, 1), (32, 4, -1, 1), (32, 4, 256, 1.1), (32, 4, 256, float("nan"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                synapse.estimate(*args)

    def test_smoke_is_synthetic(self):
        result = synapse.smoke()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["evidence_class"], "synthetic")
        self.assertFalse(result["hardware_benchmark"])
