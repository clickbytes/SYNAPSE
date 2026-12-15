import json
import unittest
from simulations.dispatch import (
    S,
    B,
    W,
    ROOT,
    Event,
    Scheduler,
    metrics,
    partitions,
    schedule,
    study,
)


class Dispatch(unittest.TestCase):
    def test_deadline(self):
        for g in (0, 1, W - 1, W):
            self.assertEqual(schedule([0, g], W), [Event((0, 1), g, g + B)])
        self.assertEqual(
            schedule([0, W + 1], W),
            [Event((0,), W, W + S), Event((1,), W + S, W + 2 * S)],
        )
        self.assertEqual(schedule([0, 2 * S], W)[-1].start, 2 * S + W)
        engine = Scheduler(W)
        self.assertEqual(engine.step(0, 1), (None, W))
        self.assertEqual(engine.step(W, 1), (Event((0, 1), W, W + B), None))

    def test_malformed(self):
        for times in ([], [1, 0], [-1], [True], [1.2]):
            with self.assertRaises(ValueError):
                schedule(times, 0)
        with self.assertRaises(ValueError):
            schedule([0], -1)

    def test_breakpoints(self):
        for g in (0, 1, W - 1, W, W + 1, 2 * S - B - 1, 2 * S - B, 2 * S - B + 1, S):
            serial, pair = [metrics([0, g], p) for p in partitions([0, g], 0)]
            self.assertEqual(serial["response_sum"] - pair["response_sum"], 2 * (W - g))
            self.assertEqual(serial["last"] - pair["last"], 2 * S - B - g)

    def test_coverage(self):
        runs = list(study())
        self.assertEqual(runs, json.loads((ROOT / "dispatch.json").read_text()))
        for r in runs:
            times = r["arrivals"]
            self.assertEqual(
                len(list(partitions(times, r["overhead"]))),
                2 if len(times) == 2 else 34,
            )
            for x in r["runs"].values():
                ids = []
                free = 0
                for batch, start, end in x["events"]:
                    self.assertGreaterEqual(start, max(free, times[batch[-1]]))
                    self.assertEqual(
                        end - start, (S if len(batch) == 1 else B) + r["overhead"]
                    )
                    ids.extend(batch)
                    free = end
                self.assertEqual(ids, list(range(len(times))))
                for k, v in r["bounds"].items():
                    self.assertGreaterEqual(x[k], v)
