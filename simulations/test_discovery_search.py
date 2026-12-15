"""Synthetic search checks without evaluating the scientific simulator."""

import json
import unittest
from dataclasses import make_dataclass
from itertools import product
from unittest.mock import patch

from simulations import discovery_search as search


class DiscoverySearchTest(unittest.TestCase):
    def test_tied_genomes_and_three_axes(self):
        points = {
            k: dict(zip(search.OBJECTIVES, v))
            for k, v in zip(
                "abcde", [(1, 1, 2), (1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 2, 2)]
            )
        }
        self.assertEqual(search.frontier(points), list("abcd"))

    @patch.object(search, "discovery")
    def test_blind_trials(self, model):
        genome = make_dataclass("Genome", search.GENES, frozen=True)
        model.space.return_value = [
            genome(*g)
            for g in product((False, True), repeat=6)
            if (not g[3] or g[2]) and (not g[5] or g[4])
        ]
        model.scenarios.return_value = product((4, 256, 4096), (1, 4), (32, 128))
        model.simulate.side_effect = lambda g, c, r, w: dict(
            cycles=c + int(g.near_kv), backing=r, link=w
        )
        report = json.loads(json.dumps(search.run()))
        self.assertEqual(model.simulate.call_count, (36 + 6 * 12) * 12)
        self.assertEqual(len(report["frontier"]), 18)
        self.assertEqual(report["space"]["000000"]["cycles"], 4 * (4 + 256 + 4096))
        prefixes = {}
        for trial in report["trials"]:
            h = trial["history"]
            ids = [row["genome"] for row in h]
            self.assertEqual(len(set(ids)), 12)
            self.assertEqual(ids[:3], prefixes.setdefault(trial["seed"], ids[:3]))
            self.assertEqual(trial["recall"], sum(k[0] == "0" for k in ids) / 18)
            if trial["method"] == "evolution":
                self.assertIsNotNone(h[3]["parent"])
            for i, row in enumerate(h):
                parent = row["parent"]
                if parent is not None:
                    self.assertIn(parent, ids[:i])
                    self.assertEqual(sum(a != b for a, b in zip(parent, ids[i])), 1)

    @patch.object(search, "discovery")
    def test_missing_space_rejected(self, model):
        model.space.return_value = []
        with self.assertRaises(ValueError):
            search.run()
        model.simulate.assert_not_called()
