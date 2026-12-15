import shutil
import unittest
from simulations.turnover import collisions, verify, synthesize


@unittest.skipUnless(
    shutil.which("yosys") or shutil.which("yowasp-yosys"), "requires Yosys"
)
class TurnoverTest(unittest.TestCase):
    def test_control(self):
        net = synthesize(8, compact=True, turnover=True)
        self.assertEqual(verify(net, turnover=True), 144)
        with self.assertRaises(ArithmeticError):
            verify(net)
        with self.assertRaises(ArithmeticError):
            verify(
                synthesize(8, mutation=True, compact=True, turnover=True), turnover=True
            )

    def test_collision(self):
        self.assertEqual(collisions(), 8)
