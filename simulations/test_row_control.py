"""Optional Yosys check of the actual synthesized bank controller."""

import json
from pathlib import Path
import shutil
import unittest


@unittest.skipUnless(
    shutil.which("yowasp-yosys") or shutil.which("yosys"), "requires Yosys"
)
class RowControlTest(unittest.TestCase):
    def test_fifo(self):
        from simulations.row_control import run

        report = run()
        for key, rows in (("4", 4), ("8", 8)):
            beats = 2 * rows
            # Two bank orientations, arbitrary fill and drain offsets with
            # one full group, only one active cursor when empty or full.
            self.assertEqual(
                report["designs"][key]["states"], 2 * (beats**2 + 2 * beats)
            )
        self.assertEqual(report["designs"]["0"]["states"], 736)
        self.assertTrue(report["mutation_rejected"])
        self.assertEqual(
            report, json.loads(Path("experiments/phase2/row-control.json").read_text())
        )
