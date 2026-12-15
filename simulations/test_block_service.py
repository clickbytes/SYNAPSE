"""Block and tile boundaries for P1."""

import json
import unittest
from pathlib import Path
from importlib.util import find_spec


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class BlockServiceTest(unittest.TestCase):
    def test_overlap(self):
        from simulations.block_service import matrix

        # 16 Q4_K blocks per tile, 30 DMA cycles. One writeback.
        self.assertEqual(matrix(32, 256, 144, 128, 1, False, False), 30 + 2 * 97)
        self.assertEqual(matrix(32, 256, 144, 128, 2, False, False), 30 + 2 * 67)
        self.assertEqual(matrix(32, 256, 144, 128, 2, False, True), 2 * (30 + 67))
        # Three Q6_K tiles, DMA dominates and final tile must drain.
        self.assertEqual(matrix(48, 256, 210, 32, 2, True, False), 3 * 117 + 35)
        with self.assertRaises(ValueError):
            matrix(17, 256, 144, 128, 2, True, False)

    def test_receipt(self):
        from simulations.block_service import run

        receipt = Path("experiments/phase2/block-service.json")
        self.assertEqual(json.loads(json.dumps(run())), json.loads(receipt.read_text()))
