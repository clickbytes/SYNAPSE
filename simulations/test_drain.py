"""Exercise the synthesized drain boundary without a model file."""

import shutil
import unittest
from simulations.row_control import Machine, synthesize


@unittest.skipUnless(
    shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
)
class DrainTest(unittest.TestCase):
    def test_partial_full_and_busy(self):
        m = Machine(synthesize(0, drain=True))
        _, state = m.step((0,) * len(m.regs), 1, 0, 0, 0)
        for r in (4, 8, 4):
            mode = int(r == 4)
            for i in range(2 * r):
                out, state = m.step(state, 0, mode, 1, 0)
                self.assertEqual((out[0], out[3], out[4]), (1, i // 2, i % 2))
                blocked, after = m.step(state, 0, mode, 1, 0, 1, 1)
                self.assertEqual((blocked[0], blocked[-1], after), (0, 0, state))
            for i in range(2 * r):
                out, state = m.step(state, 0, mode, 1, 1, 1, 1)
                self.assertEqual(
                    (out[0], out[1], out[6], out[7], out[8]), (0, 1, i % r, i // r, 0)
                )
            out, state = m.step(state, 0, mode, 1, 1, 1, 0)
            self.assertEqual((out[0], out[-1]), (0, 0))
            out, state = m.step(state, 0, mode, 1, 1, 1, 1)
            self.assertEqual((out[0], out[-1]), (0, 1))
