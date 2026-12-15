import json
import unittest
from simulations.p1_reuse import ARCHIVE, compare, read


class Reuse(unittest.TestCase):
    def test_receipt(self):
        folder = ARCHIVE.parent / "reuse"
        serial = read(ARCHIVE / "stream.txt")
        group = read(folder / "stream.txt")
        summary = json.loads((folder / "summary.json").read_text())
        self.assertEqual(
            summary.pop("trace_sha256"),
            json.loads((folder / "execution.json").read_text())["trace_sha256"],
        )
        self.assertEqual(compare(serial, group), summary)
        self.assertEqual(sum(summary["storage"].values()), 2343244)
        for column in (1, 8, 9, 10):
            group[7][column] += 1
            with self.assertRaises(ValueError):
                compare(serial, group)
            group[7][column] -= 1
        with self.assertRaises(ValueError):
            compare(serial, group[:-1])
