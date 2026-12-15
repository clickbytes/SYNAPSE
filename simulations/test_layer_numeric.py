"""Synthetic layer tests without a downloaded model or accelerator."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from simulations.discovery_numeric import central
from simulations.layer_numeric import (
    GAINS,
    MATRICES,
    PROBES,
    _decode,
    compare,
    layer,
    project,
)


class LayerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(4, 16))
        shapes = dict(
            attn_q=(128, 16),
            attn_k=(32, 16),
            attn_v=(32, 16),
            attn_output=(16, 128),
            ffn_gate=(24, 16),
            ffn_up=(24, 16),
            ffn_down=(16, 24),
        )
        self.w = {name: rng.normal(0, 0.1, size) for name, size in shapes.items()}
        self.w.update(
            attn_norm=np.ones(16),
            attn_q_norm=np.ones(4),
            attn_k_norm=np.ones(4),
            ffn_norm=np.ones(16),
        )

    def test_owner_projections(self):
        for mode in ("rows", "columns"):
            m = self.w["attn_q"]
            np.testing.assert_allclose(project(m, self.x[0], mode), m @ self.x[0])
        with self.assertRaises(ValueError):
            project(m, self.x[0], "invalid")

    def test_packed_manifest(self):
        try:
            from gguf import GGMLQuantizationType as Kind
        except ImportError:
            self.skipTest("requires gguf")
        tensors = {}
        for i, name in enumerate(MATRICES + GAINS):
            if name in MATRICES:
                kind, stride = (Kind.Q6_K, 210) if i % 2 else (Kind.Q4_K, 144)
                data = np.zeros((136, stride), dtype="u1")
                shape = (256, 136)
            else:
                kind, data, shape = Kind.F32, np.ones(8, dtype="f"), (8,)
            tensors[f"blk.1.{name}.weight"] = SimpleNamespace(
                tensor_type=kind, data=data, n_bytes=data.nbytes, shape=shape
            )
        weights, manifest = _decode(tensors, 1)
        for i, name in enumerate(MATRICES):
            self.assertEqual(weights[name].shape, (136, 256))
            self.assertFalse(weights[name].any())
            self.assertEqual(manifest[name]["bytes"], 136 * (210 if i % 2 else 144))
        tensors["blk.1.attn_q.weight"].n_bytes -= 1
        with self.assertRaises(ValueError):
            _decode(tensors, 1)

    def test_independent_paths_and_full_attention(self):
        x, y = self.x, self.x.copy()
        for _ in range(4):
            a = layer(x, self.w, "rows")
            b = layer(y, self.w, "columns")
            self.assertEqual(compare(a, b)["misses"], 0)
            for key in PROBES:
                np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=1e-12)
            full = central(*(a[name].reshape(4, -1, 4) for name in ("q", "k", "v")))
            np.testing.assert_allclose(a["attention"], full, atol=1e-12)
            residual = x + full @ self.w["attn_output"].T
            norm = residual / np.sqrt(
                np.mean(residual**2, axis=1, keepdims=True) + 1e-6
            )
            z = norm @ self.w["ffn_gate"].T
            ff = z / (1 + np.exp(-z)) * (norm @ self.w["ffn_up"].T)
            np.testing.assert_allclose(
                a["output"], residual + ff @ self.w["ffn_down"].T, atol=1e-12
            )
            x, y = a["output"], b["output"]

    def test_prefix_and_failures(self):
        full = layer(self.x, self.w, "columns")
        for n in range(1, 4):
            prefix = layer(self.x[:n], self.w, "columns")
            for key in PROBES:
                np.testing.assert_array_equal(prefix[key], full[key][:n])
        changed = {k: v.copy() for k, v in full.items()}
        changed["k"][1, 0] += 1
        changed["output"][3, 0] = np.nan
        result = compare(changed, full)
        self.assertEqual(result["misses"], 2)
        self.assertEqual(result["probes"]["k"]["misses_by_position"], [0, 1, 0, 0])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
