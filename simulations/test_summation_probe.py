"""Synthetic arithmetic controls for the layer 35 summation diagnostic."""

import json
import unittest

import numpy as np

from simulations.residual_probe import _fp32
from simulations.summation_probe import (
    ORDERS,
    _different,
    compare,
    partials,
    reduce_groups,
)


class SummationTest(unittest.TestCase):
    def test_strict_products_and_group_boundaries(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(2, 768)).astype("f")
        w = rng.normal(size=(129, 768)).astype("f")
        actual = partials(x, w)
        self.assertEqual(actual.shape, (3, 2, 129))
        self.assertFalse(actual.flags.writeable)
        for g in range(3):
            expected = np.zeros((2, 129), dtype="f")
            for j in range(256 * g, 256 * g + 256):
                expected += x[:, j, None] * w[:, j]
            np.testing.assert_array_equal(actual[g].view("u4"), expected.view("u4"))
        with self.assertRaises(ValueError):
            partials(x[:, :-1], w[:, :-1])

    def test_odd_tail_and_cancellation(self):
        a = np.array([2**26, 1, -(2**26), 2, 1], dtype="f")[:, None, None]
        old = a.copy()
        for order, target in zip(ORDERS, [3, 4, 1, 4], strict=True):
            self.assertEqual(reduce_groups(a, order).item(), target)
            np.testing.assert_array_equal(a, old)
        z = np.zeros((1, 2), dtype="f")
        delta = _different(z, -z)
        self.assertEqual(delta["changed_elements"], 2)
        self.assertEqual(delta["changed_bits"], 2)

    def test_common_and_own_products(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(4, 256)).astype("f")
        w = {"ffn_norm": np.ones(256)}
        for name in ("gate", "up", "down"):
            shape = (768, 256) if name != "down" else (256, 768)
            w["ffn_" + name] = rng.normal(0, 0.1, shape).astype("f").astype("d")
        base = _fp32(x, w)
        report = compare(base, w)
        json.dumps(report, allow_nan=False)
        self.assertEqual(
            report["changed_output_vs_forward"], {"own": True, "common": True}
        )
        hashes = set()
        common = partials(base["product"], w["ffn_down"])
        forward = x + reduce_groups(common, "forward")
        for name, row in report["orders"].items():
            hashes.add(row["own_down_partial_sha256"])
            self.assertEqual(row["common"]["vs_fp64"]["output"]["values"], 1024)
            self.assertEqual(row["own"]["vs_forward"]["gate"]["changed_bits"], 0)
            self.assertEqual(
                _different(x + reduce_groups(common, name), forward),
                row["common"]["vs_forward"]["output"],
            )
            if name == "forward":
                self.assertEqual(row["own"]["vs_forward"]["output"]["changed_bits"], 0)
        self.assertEqual(len(hashes), 1)
        self.assertNotIn(report["partial_sha256"]["common_down"], hashes)


if __name__ == "__main__":
    unittest.main()
