"""Synthetic checks for the Discovery II common mathematical workload."""

import json
import unittest

import numpy as np

from simulations.discovery_numeric import central, compare


class DiscoveryNumericTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.q = rng.normal(size=(4, 32, 4))
        self.k = rng.normal(size=(4, 8, 4))
        self.v = rng.normal(size=(4, 8, 4))
        self.w = rng.normal(size=(128, 128))

    def test_uniform_probabilities_and_causal_grouping(self):
        self.q.fill(0)
        prefix = np.cumsum(self.v, axis=0) / np.arange(1, 5)[:, None, None]
        expected = np.repeat(prefix, 4, axis=1).reshape(4, 128)
        np.testing.assert_allclose(central(self.q, self.k, self.v), expected)
        result = compare(self.q, self.k, self.v, expected, self.w)
        self.assertEqual(result["coverage"]["private_prefix_lengths"], [1, 2, 3, 4])
        self.assertEqual(result["coverage"]["shared_tiles"], 2)
        self.assertTrue(all(x["misses"] == 0 for x in result["errors"].values()))

    def test_private_prefixes_and_projection(self):
        expected = central(self.q, self.k, self.v)
        self.v[-1] += 20
        errors = compare(self.q, self.k, self.v, expected, self.w)["errors"]
        for key in ("central_vs_archive", "kv_heads_vs_archive"):
            self.assertEqual(errors[key]["misses_by_position"], [0, 0, 0, 128])
        for key in (
            "kv_heads_vs_central",
            "kv_heads",
            "row_shards",
            "shared_tiles",
            "column_partials",
            "streaming",
        ):
            self.assertEqual(errors[key]["values"], 512)
            self.assertEqual(errors[key]["misses"], 0)

    def test_nonfinite_and_bad_shape(self):
        expected = central(self.q, self.k, self.v)
        expected[1, 2] = np.nan
        result = compare(self.q, self.k, self.v, expected, self.w)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["errors"]["kv_heads_vs_archive"]["misses"], 1)
        with self.assertRaises(ValueError):
            compare(self.q, self.k, self.v, expected, self.w[:-1])


if __name__ == "__main__":
    unittest.main()
