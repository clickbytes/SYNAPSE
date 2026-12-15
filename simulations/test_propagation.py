import unittest
import numpy as np
from simulations.propagation import ff, compare, normalize
from simulations.residual_probe import _fp32
from simulations.accumulation import evaluate


class Propagation(unittest.TestCase):
    def test_ff(self):
        rng = np.random.default_rng(77)
        x = rng.normal(size=(4, 256)).astype("f")
        weights = {"ffn_norm": np.ones(256, dtype="f")}
        for name in ("gate", "up", "down"):
            shape = (768, 256) if name != "down" else (256, 768)
            weights["ffn_" + name] = rng.normal(0, 0.1, shape).astype("f")
        base = _fp32(x, weights)
        expected = evaluate(base, weights, "balanced_balanced")
        original = x.copy()
        for order in ("forward", "balanced_balanced"):
            from simulations.summation_probe import digest

            result = ff(x, weights, order)
            self.assertEqual(digest(result), expected[order]["output_sha256"])
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(x, original)
        with self.assertRaises(ValueError):
            ff(x, weights, "bad")

    def test_head(self):
        for dtype in ("f", "d"):
            z = np.array([[3.0, 4.0]], dtype=dtype)
            h = normalize(z, np.ones(2, dtype=dtype))
            self.assertEqual(h.dtype, z.dtype)
            np.testing.assert_allclose(h, z / np.sqrt(12.5 + 1e-6), atol=1e-6)

    def test_gate(self):
        z = np.zeros((1, 12), dtype="f")
        x = z.copy()
        x[0, 1] = 1
        self.assertEqual(
            compare(dict(fp32=z, fp64=x.astype("d")))["fp32"]["vs_fp64"]["misses"], 1
        )
        z[0, 1] = np.nan
        with self.assertRaises(ValueError):
            compare(dict(fp32=z, fp64=x))
