"""Synthetic Liberty and held-bus tests without external model data."""

import hashlib
import random
import unittest
from unittest.mock import Mock, patch

from simulations import pin_load


FIXTURE = """
library (sample) {
    capacitive_load_unit (1,ff);
    voltage_unit : "1V";
    nom_voltage : 1.2;
    /* nom_voltage : 9; */
    cell (DFF_X1) {
        pin (CK) { direction : input; capacitance : 2; }
        pin (D) { direction : input; rise_capacitance : 3; capacitance : 0.9; }
    }
    cell (BUF_X1) {
        pin (Z) { direction : output; max_capacitance : 5e1; }
    }
}
"""


class LibertyTest(unittest.TestCase):
    def parse_fixture(self, text):
        source = Mock()
        source.read_bytes.return_value = text.encode()
        digest = hashlib.sha256(text.encode()).hexdigest()
        with patch.object(pin_load, "LIBRARY_SHA256", digest):
            return pin_load.parse(source)

    def test_scoped_pins(self):
        self.assertEqual(
            self.parse_fixture(FIXTURE),
            dict(
                sha256=hashlib.sha256(FIXTURE.encode()).hexdigest(),
                pin_ff=0.9,
                max_ff=50,
                volts=1.2,
            ),
        )

    def test_wrong_digest(self):
        source = Mock()
        source.read_bytes.return_value = FIXTURE.encode()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            pin_load.parse(source)

    def test_invalid_parameters(self):
        for old, new in [
            ("1,ff", "1,pf"),
            ("1V", "1mV"),
            ("1.2", "nan"),
            ("0.9", "0"),
            ("5e1", "inf"),
            ("output", "input"),
            ("pin (D)", "pin (DN)"),
            ("0.9;", "0.9; capacitance : 2;"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.parse_fixture(FIXTURE.replace(old, new))


class TransitionTest(unittest.TestCase):
    def test_held_beat(self):
        self.assertEqual(pin_load.transitions(b"\xff", 1, 100), (8, 0))
        self.assertEqual(pin_load.transitions(b"\x03\x06", 1, 3), (7, 5))
        self.assertEqual(pin_load.transitions(bytes(24), 8), (0, 0))

    def test_bit_replay(self):
        rng = random.Random(7)
        for width in (1, 8, 16, 64):
            data = rng.randbytes(width * 9)
            for count in (1, 2, 4, 8):
                rises = falls = 0
                for lane in range(width):
                    for bit in range(8):
                        previous = 0
                        for byte in (data * count)[lane::width]:
                            current = byte >> bit & 1
                            rises += current > previous
                            falls += current < previous
                            previous = current
                self.assertEqual(
                    pin_load.transitions(data, width, count), (rises, falls)
                )

    def test_invalid_stream(self):
        for args in [(b"", 1), (b"x", 2), (b"x", 0), (b"x", 1, 0), (b"x", 1, 1.5)]:
            with self.assertRaises(ValueError):
                pin_load.transitions(*args)
