"""Single group, continuous then paused exactly at the last retirement."""

import shutil
import unittest
from simulations.row_control import Machine, synthesize


@unittest.skipUnless(
    shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
)
class HoldTest(unittest.TestCase):
    def test_tail(self):
        machine = Machine(synthesize(0, hold=True))
        for r in (4, 8):
            _, state = machine.step((0,) * len(machine.regs), 1, int(r == 8), 0, 0)
            last = 4 * r + 12
            for t in range(last + 18):
                advance = int(not last <= t < last + 17)
                out, state = machine.step(
                    state,
                    0,
                    int(r == 4),
                    int(t < 2 * r),
                    1,
                    int(t >= 2 * r),
                    advance=advance,
                )
                self.assertEqual(out[10], int(2 * r < t <= 4 * r))
                self.assertEqual(out[13], int(2 * r + 12 < t < last or t == last + 17))
                self.assertEqual(out[8], int(t == last + 17))
                if not advance:
                    self.assertFalse(out[14])
