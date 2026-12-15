import unittest
from simulations.buffer_tree import check, insert


class BufferTest(unittest.TestCase):
    def setUp(self):
        self.caps = {("BUF_X1", "A"): 1}
        self.net = dict(
            ports={},
            cells={"src": dict(type="BUF_X1", connections={"A": [1], "Z": [2]})},
        )
        for i in range(65):
            self.net["cells"][str(i)] = dict(
                type="BUF_X1", connections={"A": [2], "Z": [3 + i]}
            )

    def test_levels(self):
        out = insert(self.net, self.caps)
        self.assertEqual(
            check(self.net, out, self.caps), dict(buffers=17, max_fanout=8, levels=3)
        )
        self.assertEqual(self.net["cells"]["0"]["connections"]["A"], [2])
        out["cells"]["0"]["connections"]["A"] = [1]
        with self.assertRaisesRegex(ArithmeticError, "contracted pin"):
            check(self.net, out, self.caps)

    def test_boundary(self):
        for i in range(8, 65):
            del self.net["cells"][str(i)]
        self.assertEqual(insert(self.net, self.caps), self.net)

    def test_cycle(self):
        out = insert(self.net, self.caps)
        root = next(c for k, c in out["cells"].items() if k.startswith("tree_"))
        root["connections"]["A"] = root["connections"]["Z"]
        with self.assertRaises(ArithmeticError):
            check(self.net, out, self.caps)
