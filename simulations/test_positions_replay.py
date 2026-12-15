import unittest
from unittest.mock import patch
from simulations import positions_replay as audit
from simulations.position_view import render, OUTPUT


class Receipts(unittest.TestCase):
    def test_screens(self):
        audit.timing()
        real = audit.read("real")
        real["rows"][-1] = real["rows"][0]
        read = audit.read
        with patch.object(
            audit, "read", side_effect=lambda n: real if n == "real" else read(n)
        ):
            with self.assertRaisesRegex(ValueError, "actual coverage"):
                audit.timing()

    def test_numeric(self):
        d = audit.read("numeric")
        audit.numerical(d)
        d["prompts"]["B"]["layers"][3]["forward_vs_fp64"][0][0].pop()
        with self.assertRaisesRegex(ValueError, "probe geometry"):
            audit.numerical(d)

    def test_dashboard(self):
        self.assertEqual(OUTPUT.read_text(encoding="utf8"), render())
