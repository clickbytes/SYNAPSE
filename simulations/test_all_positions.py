"""Synthetic controls for per-position fidelity, isolation and scoring."""

import unittest
import numpy as np

from simulations import all_positions as ap
from simulations.propagation import ff, normalize


class PositionTest(unittest.TestCase):
    def test_intervention_matches_previous_function(self):
        rng = np.random.default_rng(16)
        residual = rng.normal(size=(4, 256)).astype("f")
        weights = dict(ffn_norm=rng.random(256).astype("f"))
        for key in ("gate", "up", "down"):
            shape = (256, 768) if key == "down" else (768, 256)
            weights["ffn_" + key] = rng.normal(0, 0.07, shape).astype("f")
        for order in ap.METHODS[2:]:
            expected = ff(residual, weights, order)
            current = ap.intervention(dict(residual=residual), weights, order)
            self.assertTrue(ap.exact(expected, current["output"]))
            self.assertEqual(current["gate"].shape, (4, 768))
            self.assertEqual(current["up"].shape, (4, 768))

    def test_head(self):
        rng = np.random.default_rng(31)
        gain = rng.random(96).astype("f")
        states = {
            p: {
                m: rng.normal(size=(4, 96)).astype("d" if m == "fp64" else "f")
                for m in ap.METHODS
            }
            for p in ("A", "B")
        }
        tiles = [rng.normal(size=(128, 96)).astype("f") for _ in range(2)]
        actual = ap.heads(states, gain, tiles)
        for p, methods in states.items():
            for m, x in methods.items():
                for j in range(len(x)):
                    h = normalize(x[j : j + 1], gain.astype(x.dtype))
                    expected = np.concatenate(
                        [h @ w.astype(x.dtype, copy=False).T for w in tiles], axis=1
                    )
                    self.assertTrue(ap.exact(expected, actual[p][m][j : j + 1]))

    def test_prefix_signed_zero_and_regression(self):
        a = {m: {"output": np.zeros((4, 2), "f")} for m in ap.METHODS}
        b = {m: {"output": np.zeros((4, 2), "f")} for m in ap.METHODS}
        b["forward"]["output"][3, 0] = 1
        b["fp32"]["output"][2, 1] = -0.0
        report = dict(checks=0, failures=[])
        ap.causality(report, 7, a, b)
        self.assertEqual(report, dict(checks=4, failures=[[7, "fp32", "output", [2]]]))
        reg = dict(sha256={}, failures=[])
        ap.regression(
            reg,
            "7",
            {m: v["output"] for m, v in b.items()},
            {m: dict(sha256=ap.digest(v["output"])) for m, v in a.items()},
        )
        self.assertEqual(reg["failures"], [["7", "fp32"], ["7", "forward"]])

    def test_fresh_no_duplicate_positions(self):
        prompts = {}
        for p in ap.PROMPTS:
            x = {m: np.zeros((4, 6), "d" if m == "fp64" else "f") for m in ap.METHODS}
            x["forward"][:, 2] = 0.5
            x["balanced_balanced"][1, 4] = 2
            prompts[p] = dict(logits=ap.summarize(x))
        total = ap.aggregate(prompts, ap.FRESH)
        self.assertEqual(total["positions"], 9)
        self.assertTrue(total["strictly_fewer"])
        self.assertEqual(total["comparisons"]["forward_vs_fp64"]["misses"], 9)
        self.assertEqual(
            total["comparisons"]["balanced_balanced_vs_fp64"]["argmax_mismatches"], 2
        )
        self.assertEqual(ap.ranks(np.ones(6))["top5"], list(range(5)))
        self.assertEqual(ap.ranks(np.ones(6))["margin"], 0)
        self.assertFalse(ap.aggregate(prompts, {"A": [1]})["strictly_fewer"])

    def test_thresholds(self):
        a = np.array([[ap.TOL, 3 * ap.TOL], [np.inf, 2 + 2 * ap.TOL]])
        b = np.array([[0, 0], [0, 2]])
        self.assertEqual(ap.errors(a, b), [[1, 1], [3 * ap.TOL, None]])
        with self.assertRaises(ValueError):
            ap.errors(a, b[:1])
