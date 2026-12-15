from importlib.util import find_spec
from pathlib import Path
import json
import shutil
import unittest


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class RequestTest(unittest.TestCase):
    def test_request(self):
        from simulations.request_enable import run

        data = run()
        frozen = json.loads(Path("experiments/phase2/request-enable.json").read_text())
        self.assertEqual(json.loads(json.dumps(data)), frozen)
        self.assertEqual(sum(data["external"]), 9969432784)
        for row in data["rows"]:
            self.assertEqual(
                row["total"], [a + b for a, b in zip(row["prefill"], row["decode"])]
            )

    def test_partial(self):
        from simulations.enable_cost import cycles

        with self.assertRaises(ValueError):
            cycles(4, [], False, 0, 0, 0, beats=321)
