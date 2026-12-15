"""Synthetic controls for the FP32 prefix substitutions."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from simulations import residual_probe as rp


class ResidualProbeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(4, 16)).astype("f")
        self.w = {
            "ffn_norm": np.ones(16),
            "ffn_gate": rng.normal(0, 0.1, size=(24, 16)).astype("f").astype("d"),
            "ffn_up": rng.normal(0, 0.1, size=(24, 16)).astype("f").astype("d"),
            "ffn_down": rng.normal(0, 0.1, size=(16, 24)).astype("f").astype("d"),
        }

    def test_isolate_residual_drift(self):
        gold = rp._fp32(self.x, self.w)
        distorted = self.x.astype("d")
        distorted[1, 0] += 1
        with (
            patch.object(rp, "reference", return_value=gold),
            patch.object(rp, "_decode", return_value=(self.w, {})),
            patch.object(
                rp, "layer", side_effect=lambda x, w, mode: rp._fp64(distorted, w, mode)
            ),
        ):
            result = rp.probe({}, self.x)
        json.dumps(result, allow_nan=False)
        for mode in ("rows", "columns"):
            cases = result[mode]
            self.assertEqual(
                cases["common_input"]["residual"]["misses_by_position"], [0, 1, 0, 0]
            )
            self.assertIn([1, 0], cases["common_input"]["output"]["miss_indices"])
            self.assertEqual(cases["common_residual"]["residual"]["max_abs"], 0)
            self.assertEqual(set(cases["common_product"]), {"down", "output"})
            self.assertEqual(set(cases["common_addends"]), {"output"})
            for name, row in cases.items():
                if name != "common_input":
                    self.assertEqual(row["output"]["misses"], 0)
            delta = (
                gold["residual"].astype("d") + gold["down"].astype("d") - gold["output"]
            )
            self.assertEqual(
                cases["common_addends"]["output"]["max_abs"], abs(delta).max()
            )

    def test_reject_reference_drift(self):
        gold = rp._fp32(self.x, self.w)
        gold["gate"][0, 0] += 1
        with (
            patch.object(rp, "reference", return_value=gold),
            patch.object(rp, "_decode", return_value=(self.w, {})),
        ):
            with self.assertRaises(AssertionError):
                rp.probe({}, self.x)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            rp.probe({}, self.x.astype("d"))


if __name__ == "__main__":
    unittest.main()
