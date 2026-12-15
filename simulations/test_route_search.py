"""Synthetic masked routing search checks. No simulator or archive imports."""

import json
import unittest
from random import Random

from simulations import route_search as search


class RouteSearchTest(unittest.TestCase):
    def test_blind_trials(self):
        keys = [format(i, "011b") for i in range(72)]
        calls = []

        def evaluate(key):
            calls.append(key)
            n = int(key, 2)
            return 1 + n, n, 0

        report = search.run(reversed(keys), evaluate)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(calls), 5 * 5 * 64 + len(keys))
        self.assertEqual(calls[-len(keys) :], keys)
        self.assertEqual(report["exhaustive"]["frontier"], keys[:1])
        starts = {}
        self.assertEqual(len(report["trials"]), 25)
        for i, trial in enumerate(report["trials"]):
            h = trial["history"]
            selected = [r["key"] for r in h]
            self.assertEqual(selected, calls[i * 64 : (i + 1) * 64])
            self.assertEqual(len(set(selected)), 64)
            self.assertTrue(set(selected) <= set(keys))
            self.assertEqual(starts.setdefault(trial["seed"], selected[0]), selected[0])
            self.assertEqual(trial["recall"], float(keys[0] in selected))
            self.assertEqual(trial["cycle_regret"], int(min(selected), 2))
            cost = report["timing"]["trials"][i]
            self.assertGreaterEqual(cost["optimizer_seconds"], cost["training_seconds"])
            if trial["method"] == "hybrid":
                self.assertEqual([x["action"] for x in h[2::2]], ["RL-A"] * 31)
            if trial["method"] == "Q-learning":
                self.assertTrue(all(x["action"] == "Q-learning" for x in h[1:]))
                for j, step in enumerate(h):
                    self.assertEqual(
                        step["reward"], int(selected[j] == min(selected[: j + 1]))
                    )
            for step in h:
                if step["parent"]:
                    self.assertEqual(
                        sum(a != b for a, b in zip(step["key"], step["parent"])), 1
                    )

    def test_td_mask_and_credit(self):
        key = "0" * 11
        sibling = key[:-1] + "1"
        table = {sibling: (1, 0.875)}
        search._td(table, key, 1, [key])
        self.assertEqual(table[key], (1, 0.5))
        self.assertEqual(table["0"], (1, 0.5**11))
        self.assertEqual(search._policy(Random(1), [key], table), key)
        search._td(table, key, 0, [key, sibling])
        self.assertEqual(table[key], (2, 0.25))
        self.assertEqual(table[key[:-1]], (2, (0.25 + 0.875) / 2))

    def test_tied_genomes_and_link_tradeoff(self):
        points = dict(
            zip(
                ["0" * 11, "1" * 11, "10" + "0" * 9, "01" + "1" * 9],
                [(2, 2, 2), (2, 2, 2), (3, 3, 1), (2, 2, 3)],
            )
        )
        report = search.run(points, points.get, 4, [1])
        self.assertEqual(set(report["exhaustive"]["frontier"]), set(list(points)[:3]))
        for trial in report["trials"]:
            self.assertEqual(trial["recall"], 1)
            self.assertEqual(trial["cycle_regret"], 0)

    def test_invalid_space_and_unstable_evaluation(self):
        key = "0" * 11
        for keys in ([key, key], ["0" * 10 + "x"], ["0" * 8], []):
            with self.assertRaises(ValueError):
                search.run(keys, self.fail, 1)
        with self.assertRaises(ValueError):
            search.run([key], self.fail, 2)
        scores = iter(range(1, 7))
        with self.assertRaisesRegex(ValueError, "non-reproducible"):
            search.run([key], lambda _: (next(scores), 0, 0), 1, [1])
