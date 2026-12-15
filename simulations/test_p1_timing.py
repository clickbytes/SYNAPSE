import unittest
from simulations.p1_timing import Hardware, tiles, simulate


class Pipeline(unittest.TestCase):
    def test_partial_and_resource_exclusion(self):
        for buffers in [1, 2]:
            h = Hardware(rows=2, buffers=buffers)
            trace = list(tiles(5, 256, 144, h))
            self.assertEqual(len(trace), 3)
            for i, (slot, begin, bus, compute, end) in enumerate(trace):
                self.assertEqual(bus - begin, 21 if i < 2 else 17)
                self.assertEqual(end - compute, 12 if i < 2 else 7)
                self.assertGreaterEqual(compute, bus)
                if i:
                    self.assertGreaterEqual(begin, trace[i - 1][2])
                    self.assertGreaterEqual(compute, trace[i - 1][4])
                if i >= buffers:
                    self.assertGreaterEqual(begin, trace[i - buffers][4])
            self.assertEqual(trace[-1][-1], 90 if buffers == 1 else 66)

    def test_capacity(self):
        rows = [
            (0, 0, "EMBED", 0, 0, 0, 210, 256, 0),
            (0, 1, "MATVEC", 1, 0, 0, 720, 5, 0),
        ]
        h = Hardware(rows=2)
        r = simulate(rows, h)
        self.assertEqual(r["tokens"][0]["weights"], 930)
        self.assertEqual(r["tokens"][0]["macs"], 1280)
        self.assertEqual(r["tokens"][0]["tiles"], 3)
        with self.assertRaises(ValueError):
            simulate(rows, Hardware(rows=2, capacity=r["allocated"] - 1))
        with self.assertRaises(ValueError):
            Hardware(buffers=3)

    def test_bad_receipt(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from simulations.p1_timing import SHA, replay

        original = Path("experiments/phase2/p1/check.json")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("simulations.p1_timing.sha", return_value=SHA),
        ):
            folder = Path(tmp)
            for key, value in [
                ("rmse", float("nan")),
                ("maximum", 3),
                ("cosine", 0),
                ("reference_top", -1),
            ]:
                check = json.loads(original.read_text())
                check["endpoints"][0][key] = value
                (folder / "check.json").write_text(json.dumps(check))
                with self.assertRaisesRegex(ValueError, "conformance"):
                    replay(folder, None)
