import unittest
from simulations.slew import propagate, insert, check


class SlewTest(unittest.TestCase):
    def test_packed(self):
        caps = {("BUF_X1", "A"): 1}
        cells = {"root": dict(type="BUF_X1", connections={"A": [1], "Z": [2]})}
        for n in range(65):
            cells[str(n)] = dict(type="BUF_X1", connections={"A": [2], "Z": [3 + n]})
        net = dict(ports={}, cells=cells)
        result = check(net, insert(net, caps, packed=True), caps)
        self.assertEqual(result, dict(buffers=12, max_fanout=8, levels=3))

    def test_transition(self):
        # Clock -> Q delay 10 ps, ramp 60 ps. The buffer delay equals its input ramp.
        net = dict(
            ports=dict(
                clk=dict(direction="input", bits=[1]),
                in_ready=dict(direction="output", bits=[3]),
            ),
            cells=dict(
                reg=dict(type="DFF_X1", connections=dict(CK=[1], Q=[2], D=[3])),
                buf=dict(type="BUF_X1", connections=dict(A=[2], Z=[3])),
            ),
        )
        caps = {("DFF_X1", "CK"): 1, ("DFF_X1", "D"): 1, ("BUF_X1", "A"): 1}
        q = ("DFF_X1", "Q", "CK")
        z = ("BUF_X1", "Z", "A")

        def table(a, b):
            return [("fall", [0, 0.1], [0, 5], [[a, a], [b, b]])]

        delay = {q: table(0.01, 0.01), z: table(0, 0.1)}
        ramp = {q: table(0.06, 0.06), z: table(0.04, 0.04)}
        net["netnames"] = {"clk": dict(bits=[1]), "state": dict(bits=[2])}
        trace = {}
        result = propagate(net, (caps, delay), ramp, 2, trace=trace)
        self.assertEqual(trace["target"], ["state[0]"])
        self.assertEqual(trace["root"], ["clk[0]"])
        self.assertEqual([x["cell"] for x in trace["steps"]], ["DFF_X1", "BUF_X1"])
        self.assertAlmostEqual(result["d_ps"], 70)
        self.assertEqual(result["ready_ps"], result["d_ps"])
        self.assertFalse(result["clamped"])
        self.assertEqual(
            propagate(net, (caps, delay), ramp, 10)["clamped"], {"load": 1}
        )
        ramp[q] = table(0.12, 0.12)
        self.assertEqual(propagate(net, (caps, delay), ramp, 2)["clamped"], {"slew": 1})
