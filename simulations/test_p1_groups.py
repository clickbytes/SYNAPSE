import json
import unittest
from simulations.p1_groups import ARCHIVE, run, tiles, matrix_cycles, Hardware


class Groups(unittest.TestCase):
    def test_receipt(self):
        expected = json.loads((ARCHIVE.parent / "reuse/timing.json").read_text())
        self.assertEqual(run(), expected)
        self.assertEqual(run(True), expected)
        for i in (0, 2):
            self.assertLess(
                expected[i + 1]["prompt"]["cycles"], expected[i]["prompt"]["cycles"]
            )
            self.assertEqual(expected[i]["feedback"], expected[i + 1]["feedback"])
        self.assertLess(
            1
            - expected[2]["feedback"]["external"] / expected[0]["feedback"]["external"],
            0.001,
        )

    def test_group_cost(self):
        h = Hardware()
        for lanes in (1, 2, 3, 7):
            for n in (16, 32, 33, 1024):
                events = list(tiles(n, 256, 144, h, lanes=lanes))
                self.assertEqual(
                    events[-1][-1], matrix_cycles(n, 256, 144, h, lanes=lanes)
                )
                self.assertEqual(
                    events[0][-1] - events[0][-2],
                    18 + 32 + 32 * lanes + (lanes + 1) // 2,
                )
