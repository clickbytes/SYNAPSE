"""Single-step pipe conservation and order over all binary occupancies."""

from importlib.util import find_spec
from itertools import product
import unittest


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class ElasticTest(unittest.TestCase):
    def test_all_occupancies(self):
        from simulations.elastic import enables

        for valid in product((False, True), repeat=12):
            old = [i if v else None for i, v in enumerate(valid)]
            for policy, sink in product(
                ("global", "occupied", "elastic"), (False, True)
            ):
                move = enables(policy, valid, sink)
                self.assertEqual(len(set(move[8:])), 1)
                if valid[-1]:
                    self.assertEqual(move[-1], sink)
                for offer in (False, True):
                    source = [-1 if offer else None] + old
                    after = [source[i] if move[i] else old[i] for i in range(12)]
                    expected = [x for x in old if x is not None]
                    if sink and valid[-1]:
                        expected.pop()
                    if offer and move[0]:
                        expected.insert(0, -1)
                    self.assertEqual([x for x in after if x is not None], expected)

    def test_bubble(self):
        from simulations.elastic import enables

        valid = [True] * 12
        valid[5] = False
        self.assertEqual(enables("elastic", valid, False), [True] * 6 + [False] * 6)
        self.assertEqual(enables("occupied", valid, False), [False] * 12)
