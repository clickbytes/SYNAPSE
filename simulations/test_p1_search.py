import json
from pathlib import Path
import unittest
from random import Random
from itertools import product
from simulations.p1_search import SPACE, propose, frontier


class Search(unittest.TestCase):
    def test_archive(self):
        d = json.loads(Path("experiments/phase2/p1/search.json").read_text())
        oracle = {tuple(g): tuple(v) if v else None for g, v in d["oracle"]}
        self.assertEqual(set(oracle), set(product(*SPACE)))
        winners = {v for g, v in frontier(oracle.items())}
        self.assertEqual(len(winners), 7)
        self.assertEqual(winners, {tuple(v) for v, g in d["verified"]})
        for run in d["runs"]:
            rng = Random(run["seed"])
            history = []
            for _ in range(16):
                genes = propose(rng, history, run["method"] == "evolution")
                history.append((genes, oracle[genes]))
            self.assertEqual(json.loads(json.dumps(history)), run["history"])
            self.assertEqual(
                len(winners.intersection(v for g, v in history)), run["covered"]
            )

    def test_tradeoff(self):
        points = [("a", (1, 2, 1)), ("b", (2, 1, 1)), ("c", (2, 2, 1)), ("d", None)]
        self.assertEqual(frontier(points), points[:2])
