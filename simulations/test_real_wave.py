"""Synthetic arithmetic and reporting checks without GGUF or a compiler."""

import unittest
from unittest.mock import patch

import numpy as np

from simulations import real_wave as rw


class RealWaveTest(unittest.TestCase):
    def test_orders_and_signed_zero(self):
        x = np.zeros((17, 2560), dtype="<f4")
        x[0] = 1
        x[1, :4] = [2**26, 1, -(2**26), 1]
        x[2, :1024:256] = x[1, :4]
        x[3] = -0.0
        x[4, -1] = 2
        for balanced, target in ((False, 1), (True, 0)):
            expected = (
                np.array([target, target, -0.0, 2], dtype="<f4").view("<u4").tolist()
            )
            self.assertEqual(rw.expected(x, balanced)[:4], expected)
        for invalid in (x[:-1], x[:, ::-1], x.astype("d")):
            with self.assertRaises(ValueError):
                rw.expected(invalid, False)

    def test_odd_tail(self):
        values = np.arange(38, dtype="f")
        self.assertEqual(rw.reduce_last(values, True), 703)

    def test_missing_and_changed_words(self):
        result = rw.comparison(
            dict(legal=True, bits=[3], trace_sha256="b"),
            dict(legal=True, trace_sha256="a"),
            [0, 1],
        )
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["unequal_rows"], [0])
        self.assertEqual(result["unequal_bits"], 2)
        self.assertFalse(result["same_trace"])
        self.assertFalse(
            rw.comparison(dict(legal=False), dict(legal=False), [0])["same_trace"]
        )

    def test_fixture_reuse(self):
        def fake(exe, length, balanced, *config, organization, operands=None):
            self.assertEqual(config, (16, 224, 2, 2, 4))
            return dict(
                legal=True,
                bits=[0] * 16,
                trace_sha256=f"{length}/{balanced}/{organization}",
            )

        tiles = (
            (key, p, np.zeros((17, length), dtype="<f4"))
            for key, length in rw.LENGTHS.items()
            for p in range(4)
        )
        with patch.object(rw, "wave", side_effect=fake) as wave:
            report = rw.study(None, tiles)
            self.assertEqual(wave.call_count, 84)
        self.assertEqual(report["expected_words"], 1152)
        self.assertEqual(report["trace_mismatches"], 0)
        self.assertTrue(report["all_words_match"])
