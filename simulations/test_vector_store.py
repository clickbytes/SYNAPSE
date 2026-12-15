"""Optional Yosys check of activation register topology and lifetime."""

from importlib.util import find_spec
import shutil
import unittest


@unittest.skipUnless(
    find_spec("gguf") and (shutil.which("yosys") or shutil.which("yowasp-yosys")),
    "requires Yosys and gguf",
)
class StoreTest(unittest.TestCase):
    def test_connections(self):
        from simulations.vector_store import run

        for row in run():
            r, b = row["r"], row["b"]
            n = 512 // b
            self.assertEqual(row["states"], 2 * (n + n * r + r))
            self.assertEqual(row["payload_regs"], 8192)
            self.assertEqual(row["output_muxes"], 4096)
            for name, count in (("input", 2 * n), ("enable", 8 * b), ("select", 4096)):
                group = row["payload_fanout"][name]
                self.assertEqual((group["min"], group["max"]), (count, count))
            self.assertEqual(
                row["cycles"][::2],
                [max(w // 8, w // 8 // r * n) + min(r, n) for w in (2560, 4096, 9728)],
            )
