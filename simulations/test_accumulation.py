"""Precision, selection and independent validation controls."""

import json
import unittest

import numpy as np

from simulations import accumulation as a
from simulations.summation_probe import compare


class AccumulationTest(unittest.TestCase):
    def test_round_before_promotion(self):
        x = np.zeros((1, 256), dtype="f")
        x[0, :2] = [1 + 2**-13, 1]
        w = np.zeros((1, 256), dtype="d")
        w[0, :2] = [1 - 2**-13, -1]
        self.assertEqual(a.inner(x, w, "inner64_balanced").item(), 0)
        self.assertEqual((x.astype("d") @ w.T).item(), -(2**-26))
        x[:] = 1
        w[0, :4] = [2**26, 1, -(2**26), 1]
        for name, value in (
            ("forward", 1),
            ("balanced_balanced", 0),
            ("inner64_balanced", 2),
        ):
            self.assertEqual(a.inner(x, w, name).item(), value)

    def test_locked_choice(self):
        methods = {
            name: dict(vs_fp64=dict(output=dict(misses=2, max_abs=1)))
            for name in a.CANDIDATES
        }
        self.assertEqual(a.choose(methods), min(a.CANDIDATES))
        methods["projection64"]["vs_fp64"]["output"]["max_abs"] = 0.5
        self.assertEqual(a.choose(methods), "projection64")
        methods["inner64_balanced"]["vs_fp64"]["output"]["misses"] = 1
        selection = dict(
            stage="select",
            tokens=list(a.IDS),
            methods=methods,
            chosen="inner64_balanced",
            model="x",
        )
        self.assertEqual(a.load_lock(json.dumps(selection), "x"), "inner64_balanced")
        selection["chosen"] = "projection64"
        with self.assertRaises(ValueError):
            a.load_lock(json.dumps(selection), "x")

    def test_replay(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 256)).astype("f")
        w = {"ffn_norm": np.ones(256)}
        for key in ("gate", "up", "down"):
            shape = (768, 256) if key != "down" else (256, 768)
            w["ffn_" + key] = rng.normal(0, 0.1, shape).astype("f").astype("d")
        base = a._fp32(x, w)
        prior = compare(base, w)
        methods = a.evaluate(base, w)
        for order, name in (
            ("forward", "forward"),
            ("balanced", "sequential_balanced"),
        ):
            for target in ("vs_fp32", "vs_fp64"):
                self.assertEqual(
                    methods[name][target], prior["orders"][order]["own"][target]
                )
        chosen = a.choose(methods)
        limited = a.evaluate(base, w, chosen)
        self.assertEqual(
            limited, {name: methods[name] for name in ("forward", "full64", chosen)}
        )
        down = methods["balanced_balanced"]["costs"]["projections"]["down"]
        self.assertEqual(down["inner_depth"] + down["cross_depth"], 10)
        self.assertEqual(down["inner_adds"] + down["cross_adds"], 512 * 767)
        self.assertEqual(methods["full64"]["vs_fp64"]["output"]["misses"], 0)
