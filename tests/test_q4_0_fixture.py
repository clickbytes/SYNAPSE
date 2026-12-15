import struct
import unittest
from fractions import Fraction

from benchmarks.q4_0_fixture import q4_0_fixture


class TestQ4Fixture(unittest.TestCase):
    def test_exact_input_quantization_and_decoded_order(self):
        fixture = q4_0_fixture()
        self.assertEqual(fixture["sha256"], {
            "input_fp32_le": "537b2211e8c1af9b5736c6c295f4271016c59b1bdcffdc294b8ec6381402d6f0",
            "q4_0_block": "c4f2fdf70c1116903472c7a78ccadc683b24d52c9a93f69c4347c15e5f3145ed",
            "decoded_fp32_le": "3f9ece4cccde5543fc74bcd218133509c271e90cb5f2907352d3c04c97e26916",
        })
        tensors = fixture["tensors"]
        inputs = struct.unpack("<32f", tensors["input_fp32_le"])
        # All values in this fixture are exact dyadics, including the scale.
        scale = Fraction(max(inputs, key=abs)) / -8
        codes = [min(15, int(Fraction(value) / scale + Fraction(17, 2))) for value in inputs]
        encoded = struct.pack("<e", float(scale)) + bytes(
            low + 16 * high for low, high in zip(codes[:16], codes[16:])
        )
        self.assertEqual(tensors["q4_0_block"], encoded)
        self.assertEqual(tensors["decoded_fp32_le"], struct.pack("<32f", *[(code - 8) * scale for code in codes]))
