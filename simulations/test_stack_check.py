"""Synthetic stack traces independent of the native scheduler."""

import struct
import unittest

from simulations.stack_check import verify


def encode(*rows):
    return b"".join(
        struct.pack("<IBcHHH", tick, owner, op.encode(), lo, hi, split)
        for tick, owner, op, lo, hi, split in rows
    )


def unit_trace(length, balanced):
    """Emit a single-context unit-latency expression by recursive splitting."""
    events = []

    def emit(lo, hi, stride):
        size = (hi - lo) // stride
        if size == 1:
            if stride == 1:
                events.append((len(events), 0, "M", lo, hi, 0))
            else:
                emit(lo, hi, 1)
            return
        left = 1 << ((size - 1).bit_length() - 1) if balanced else size - 1
        split = lo + stride * left
        emit(lo, split, stride)
        emit(split, hi, stride)
        events.append((len(events), 0, "A", lo, hi, split))

    emit(0, length, 256 if length > 256 else 1)
    events.append((len(events), 0, "S", 0, length, 0))
    return encode(*events)


class StackCheckTest(unittest.TestCase):
    def test_sequential_and_odd_carry(self):
        for length, left, tree in ((1, 1, 1), (7, 2, 3), (256, 2, 9), (768, 3, 10)):
            for mode, peak in ((False, left), (True, tree)):
                trace = unit_trace(length, mode)
                self.assertEqual(
                    verify(trace, length, mode, 1, peak, 1, 1, 1),
                    dict(cycles=2 * length, peak_words=peak),
                )
                if peak > 1:
                    with self.assertRaises(ValueError):
                        verify(trace, length, mode, 1, peak - 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            verify(unit_trace(7, False), 7, True, 1, 16, 1, 1, 1)

    def test_dual_issue_and_grant_order(self):
        # A store consumes no write port, so it can issue alongside a product.
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 1, "M", 0, 1, 0),
            (1, 0, "S", 0, 1, 0),
            (2, 1, "S", 0, 1, 0),
        ]
        args = (1, False, 2, 2, 2, 1, 1)
        self.assertEqual(verify(encode(*rows), *args), dict(cycles=3, peak_words=1))
        with self.assertRaises(ValueError):
            verify(encode(rows[0], rows[2], rows[1], rows[3]), *args)
        with self.assertRaises(ValueError):
            verify(encode(*rows), 1, False, 2, 2, 1, 1, 1)

    def test_pending_write_and_idle_cursor(self):
        # At cycle 4 a one-cycle add would collide with context 1's
        # multiplier write at 5. Cycle 5 must resume with context 0.
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 1, "M", 0, 1, 0),
            (2, 0, "M", 1, 2, 0),
            (3, 1, "M", 1, 2, 0),
            (5, 0, "A", 0, 2, 1),
            (6, 1, "A", 0, 2, 1),
            (7, 0, "S", 0, 2, 0),
            (8, 1, "S", 0, 2, 0),
        ]
        args = (2, False, 2, 4, 2, 2, 1)
        self.assertEqual(verify(encode(*rows), *args), dict(cycles=9, peak_words=2))
        for i, value in enumerate((4, 1, "M", 1, 1, 0)):
            altered = list(rows[4])
            altered[i] = value
            with self.assertRaises(ValueError):
                verify(encode(*rows[:4], altered, *rows[5:]), *args)
        with self.assertRaises(ValueError):
            verify(encode(*rows), 2, False, 2, 3, 2, 2, 1)

    def test_drained_store_and_invalid_payloads(self):
        rows = [
            (0, 0, "M", 0, 1, 0),
            (1, 0, "M", 1, 2, 0),
            (3, 0, "A", 0, 2, 1),
            (7, 0, "S", 0, 2, 0),
        ]
        args = (2, False, 1, 2, 2, 2, 4)
        raw = encode(*rows)
        self.assertEqual(verify(raw, *args)["cycles"], 8)
        for malformed in (
            raw[:-1],
            raw + b"x",
            raw[12:],
            raw + raw,
            encode(*rows[:-1], (8, 0, "S", 0, 2, 0)),
        ):
            with self.assertRaises(ValueError):
                verify(malformed, *args)
        with self.assertRaises(ValueError):
            verify(raw, 2, False, 1, 2, 0, 2, 4)
