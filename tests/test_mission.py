import json
import unittest

import importlib.util

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Install NumPy to replay the mission models")

from benchmarks.paired import SHORT as SPLIT, eligible
from simulations.reference import BASE, demand, fit, simulate, metrics, work
from simulations.search import TRAIN, describe, predict, pipeline


class MissionTests(unittest.TestCase):
    def test_quality_gate(self):
        for key, bad in [("rmse", 0.151), ("maximum", 2.01), ("cosine", 0.9989)]:
            edge = dict(rmse=0.15, maximum=2.0, cosine=0.999)
            self.assertTrue(eligible([edge, edge]))
            self.assertFalse(eligible([edge, {**edge, key: bad}]))

    def test_split_and_work(self):
        self.assertEqual(list(TRAIN[:4]), SPLIT["train"])
        contexts = sum(SPLIT.values(), [])
        self.assertEqual(len(set(contexts)), len(contexts))
        self.assertEqual(work(512, "pp")["weights"], 2490000000)
        self.assertEqual(work(513, "pp")["weights"], 4740000000)
        self.assertEqual(work(512, "tg")["weights"], 32 * 2490000000)
        self.assertEqual(work(513, "tg")["kv"] - work(512, "tg")["kv"], 32 * 147456)

    def test_leakage_and_overlap(self):
        rows = [
            dict(
                backend=b,
                context=n,
                split="train",
                pp_ms=demand(n, "pp")[0] / 1e10,
                tg_ms=demand(n, "tg")[1] / 1e8,
            )
            for b in ("cpu", "gpu")
            for n in SPLIT["train"]
        ]
        model = fit(rows)
        self.assertEqual(model, fit(rows + [dict(backend="cpu", split="test")]))
        for r in rows:
            simulate(r, model)
            self.assertAlmostEqual(
                r["pp_ms"] + r["pp_residual_ms"], max(r["pp_services_ms"])
            )
        self.assertEqual(len(list(metrics(rows))), 4)

    def test_two_slot_recurrence(self):
        for stages in ([1, 1, 1], [9, 1, 1], [2, 5, 4]):
            for tiles in range(1, 13):
                free = [0] * 3
                ends = [0, 0]
                for _ in range(tiles):
                    t = ends[-2]
                    for i, x in enumerate(stages):
                        free[i] = t = max(t, free[i]) + x
                    ends.append(t)
                self.assertAlmostEqual(pipeline(stages, tiles) * tiles, ends[-1])

    def test_freeze(self):
        rows = json.loads((BASE / "search/population.json").read_text())
        self.assertGreaterEqual(len({r["id"] for r in rows}), 1000)
        self.assertEqual({r["family"] for r in rows}, set("ABCDEFGHIJ"))
        for r in rows:
            g = describe(r)
            self.assertFalse(g["invalid"])
            self.assertEqual(g["id"], r["id"])
        chosen = min(
            (r for r in rows if "queue_score" in r),
            key=lambda r: (r["pessimistic"], r["power"], r["area"], r["id"]),
        )
        self.assertEqual(chosen, json.loads((BASE / "search/best.json").read_text()))
        for n in TRAIN:
            for a, b in zip(predict(chosen, n, 0.7), predict(chosen, n)):
                self.assertGreaterEqual(a, b)
        with self.assertRaises(ValueError):
            predict(dict(chosen, channels=100), 128)
