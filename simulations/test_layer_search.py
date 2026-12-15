"""Synthetic masked-search checks, independent of the layer simulator."""

import json
import unittest

from simulations import layer_search as search


class LayerSearchTest(unittest.TestCase):
    def test_blind_calls_and_costs(self):
        keys = [format(i, "08b") for i in range(0, 100, 3)]
        calls = []

        def evaluate(key):
            calls.append(key)
            n = int(key, 2)
            return 1 + n, 100 - n, 0

        report = search.run(reversed(keys), evaluate)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(calls), 4 * 3 * 24 + len(keys))
        self.assertEqual(calls[-len(keys) :], keys)
        self.assertEqual(report["exhaustive"]["frontier"], keys)
        starts = {}
        self.assertEqual(len(report["trials"]), 12)
        for i, trial in enumerate(report["trials"]):
            h = trial["history"]
            selected = [r["key"] for r in h]
            self.assertEqual(selected, calls[i * 24 : (i + 1) * 24])
            self.assertEqual(len(set(selected)), 24)
            self.assertTrue(set(selected) <= set(keys))
            self.assertEqual(starts.setdefault(trial["seed"], selected[0]), selected[0])
            self.assertEqual(trial["recall"], 24 / len(keys))
            self.assertEqual(trial["cycle_regret"], int(min(selected), 2))
            cost = report["timing"]["trials"][i]
            self.assertGreaterEqual(cost["optimizer_seconds"], cost["training_seconds"])
            if trial["method"] == "hybrid":
                self.assertEqual([x["action"] for x in h[2::2]], ["RL-A"] * 11)
                self.assertTrue(all(x["reward"] == 1 for x in h))

    def test_ties_and_exhaustion(self):
        values = {
            "00000000": (1, 1, 1),
            "00000001": (1, 1, 1),
            "00000011": (1, 2, 1),
            "11111111": (2, 0, 1),
        }
        result = search.run(values, values.get, 4, [1])
        self.assertEqual(
            result["exhaustive"]["frontier"], ["00000000", "00000001", "11111111"]
        )
        for trial in result["trials"]:
            self.assertEqual(trial["covered"], 3)
            self.assertEqual(trial["recall"], 1)
            self.assertEqual(trial["cycle_regret"], 0)
            for row in trial["history"]:
                if row["parent"]:
                    self.assertEqual(
                        sum(a != b for a, b in zip(row["key"], row["parent"])), 1
                    )

    def test_prefix_credit(self):
        table = {}
        search._learn(table, "00110000", 1)
        search._learn(table, "00111111", 0)
        self.assertEqual(table["0011"], (2, 0.5))
        self.assertEqual(table["00110"], (1, 1))

    def test_bad_inputs_and_unstable_evaluation(self):
        key = "0" * 8
        for keys in ([key, key], ["0000000x"], ["1"], []):
            with self.assertRaises(ValueError):
                search.run(keys, self.fail, 1)
        with self.assertRaises(ValueError):
            search.run([key], self.fail, 2)
        with self.assertRaises(ValueError):
            search.run([key], lambda _: (0, 0, 0), 1)
        scores = iter(range(1, 6))
        with self.assertRaisesRegex(ValueError, "non-reproducible"):
            search.run([key], lambda _: (next(scores), 0, 0), 1, [1])
